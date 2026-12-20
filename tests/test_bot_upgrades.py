import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import main as bot_main
from forecasting_tools import (
    BinaryQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    PredictedOption,
    PredictedOptionList,
)
from integrations.keenable_searcher import KeenableSearcher


def _make_binary_question() -> BinaryQuestion:
    return BinaryQuestion(
        question_text="Will X happen?",
        background_info="bg",
        resolution_criteria="crit",
        fine_print="fp",
    )


def _make_mc_question(options: list[str]) -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question_text="Which option?",
        background_info="bg",
        resolution_criteria="crit",
        fine_print="fp",
        options=options,
    )


def _make_bot() -> bot_main.FallTemplateBot2026:
    dummy = GeneralLlm(model="openai/mock-model", api_key="mock", api_base="https://example.com")
    return bot_main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        publish_reports_to_metaculus=False,
        llms={
            "default": dummy,
            "summarizer": dummy,
            "researcher": "keenable",
            "parser": dummy,
        },
    )


class TestAggregation(unittest.IsolatedAsyncioTestCase):
    async def test_binary_winsorized_log_odds_normal(self) -> None:
        bot = _make_bot()
        q = _make_binary_question()
        pooled = await bot._aggregate_predictions([0.35, 0.55, 0.70], q)
        self.assertAlmostEqual(pooled, 0.5359, places=3)

    async def test_binary_winsorized_log_odds_outlier_guard(self) -> None:
        bot = _make_bot()
        q = _make_binary_question()
        # Median logit is logit(0.55) ~ 0.2007; 0.01 logit (~-4.595) is clipped to ~-1.2993
        pooled = await bot._aggregate_predictions([0.60, 0.55, 0.01], q)
        self.assertGreater(pooled, 0.42)
        self.assertLess(pooled, 0.56)

    async def test_binary_clamping_bounds(self) -> None:
        bot = _make_bot()
        q = _make_binary_question()
        low = await bot._aggregate_predictions([0.0, 0.0, 0.001], q)
        high = await bot._aggregate_predictions([1.0, 1.0, 0.999], q)
        self.assertGreaterEqual(low, 0.01)
        self.assertLessEqual(high, 0.99)

    async def test_multiple_choice_geometric_mean_normalized(self) -> None:
        bot = _make_bot()
        q = _make_mc_question(["A", "B", "C"])
        preds = [
            PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name="A", probability=0.60),
                    PredictedOption(option_name="B", probability=0.30),
                    PredictedOption(option_name="C", probability=0.10),
                ]
            ),
            PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name="A", probability=0.80),
                    PredictedOption(option_name="B", probability=0.20),
                    PredictedOption(option_name="C", probability=0.0),
                ]
            ),
        ]
        agg = await bot._aggregate_predictions(preds, q)
        prob_map = {opt.option_name: opt.probability for opt in agg.predicted_options}
        self.assertAlmostEqual(sum(prob_map.values()), 1.0, places=6)
        self.assertGreater(prob_map["A"], prob_map["B"])
        self.assertGreater(prob_map["B"], prob_map["C"])
        self.assertGreater(prob_map["C"], 0.0)


class TestEnsembleSlotsAndHelpers(unittest.IsolatedAsyncioTestCase):
    async def test_next_ensemble_slot_concurrent_no_duplicates(self) -> None:
        bot = _make_bot()
        q = _make_binary_question()

        async def grab_slot() -> int:
            s = bot._next_ensemble_slot(q)
            await asyncio.sleep(0.01)
            return s

        slots = await asyncio.gather(grab_slot(), grab_slot(), grab_slot())
        self.assertEqual(set(slots), {0, 1, 2})

    def test_parse_search_queries_variants(self) -> None:
        self.assertEqual(
            bot_main.parse_search_queries(
                '```json\n["q1", "q2", "q3", "q4"]\n```', "fallback"
            ),
            ["q1", "q2", "q3"],
        )
        self.assertEqual(
            bot_main.parse_search_queries(
                'Here are queries: ["a", "a", "b"]', "fallback"
            ),
            ["a", "b"],
        )
        self.assertEqual(
            bot_main.parse_search_queries("not valid json at all", "fallback"),
            ["fallback"],
        )

    def test_rotate_models(self) -> None:
        models = ["m0", "m1", "m2", "m3"]
        self.assertEqual(bot_main._rotate_models(models, 1), ["m1", "m2", "m3", "m0"])
        self.assertEqual(bot_main._rotate_models(models, 2), ["m2", "m3", "m0", "m1"])
        self.assertEqual(bot_main._rotate_models(["only"], 2), ["only"])


class TestFallbackDashScopeLlm(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        bot_main.FallbackDashScopeLlm._exhausted_models.clear()

    def tearDown(self) -> None:
        bot_main.FallbackDashScopeLlm._exhausted_models.clear()

    def test_requires_thinking_and_glm_no_disable_flag(self) -> None:
        self.assertTrue(bot_main.FallbackDashScopeLlm._requires_thinking("glm-5.4"))
        self.assertFalse(
            bot_main.FallbackDashScopeLlm._requires_thinking("deepseek-v4.1-flash-1214")
        )
        glm_llm = bot_main.FallbackDashScopeLlm(
            models=["glm-5.4", "qwen4-max", "deepseek-v4.1-flash-1214"],
            api_key="mock",
            disable_thinking=True,
            timeout=90,
            thinking_timeout=180,
        )
        glm_kwargs = glm_llm._build_call_kwargs("glm-5.4")
        self.assertNotIn("extra_body", glm_kwargs)
        self.assertEqual(glm_kwargs.get("timeout"), 180)
        qwen_kwargs = glm_llm._build_call_kwargs("qwen4-max")
        self.assertEqual(qwen_kwargs.get("extra_body"), {"enable_thinking": False})
        self.assertEqual(qwen_kwargs.get("timeout"), 90)
        ds_kwargs = glm_llm._build_call_kwargs("deepseek-v4.1-flash-1214")
        self.assertEqual(ds_kwargs.get("extra_body"), {"enable_thinking": False})
        kimi_llm = bot_main.FallbackDashScopeLlm(
            models=["kimi-k3.1-pro"],
            api_key="mock",
            temperature=0.35,
        )
        self.assertNotIn("temperature", kimi_llm._build_call_kwargs("kimi-k3.1-pro"))

    async def test_failover_transient_does_not_mark_exhausted(self) -> None:
        llm = bot_main.FallbackDashScopeLlm(
            models=["qwen4-max", "kimi-k3.1-pro"],
            api_key="mock",
            disable_thinking=True,
        )
        with (
            patch.object(
                GeneralLlm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=[TimeoutError("read timed out"), "ok-from-kimi"],
            ),
            patch.object(
                llm._shared_limiter,
                "wait_till_able_to_acquire_resources",
                new_callable=AsyncMock,
            ),
        ):
            res = await llm.invoke("hello")
        self.assertEqual(res, "ok-from-kimi")
        self.assertEqual(llm.last_used_model, "kimi-k3.1-pro")
        self.assertNotIn("qwen4-max", bot_main.FallbackDashScopeLlm._exhausted_models)

    async def test_failover_quota_marks_exhausted(self) -> None:
        llm = bot_main.FallbackDashScopeLlm(
            models=["qwen4-max", "kimi-k3.1-pro"],
            api_key="mock",
            disable_thinking=True,
        )
        with (
            patch.object(
                GeneralLlm,
                "invoke",
                new_callable=AsyncMock,
                side_effect=[RuntimeError("AllocationQuota.FreeTierOnly"), "ok-from-kimi"],
            ),
            patch.object(
                llm._shared_limiter,
                "wait_till_able_to_acquire_resources",
                new_callable=AsyncMock,
            ),
        ):
            res = await llm.invoke("hello")
        self.assertEqual(res, "ok-from-kimi")
        self.assertIn("qwen4-max", bot_main.FallbackDashScopeLlm._exhausted_models)


class TestKeenableSearcher(unittest.TestCase):
    def test_search_multi_dedups_truncates_and_survives_partial_failure(self) -> None:
        searcher = KeenableSearcher(max_results=5, max_retries=1)
        side_effects = [
            [
                {"title": "Doc 1", "url": "https://example.com/a/", "description": "x" * 200},
                {"title": "Doc 2", "url": "https://example.com/b", "description": "short"},
            ],
            RuntimeError("network blip"),
            [
                {"title": "Doc 1 dup", "url": "https://EXAMPLE.COM/a", "description": "dup"},
                {"title": "Doc 3", "url": "https://example.com/c", "description": "third"},
            ],
        ]
        with patch.object(searcher, "_search", side_effect=side_effects):
            out = searcher.search_multi(
                ["query one", "query two", "query three"],
                max_results_per_query=4,
                max_total_results=10,
                max_snippet_chars=50,
            )
        self.assertIn("Search queries run:", out)
        self.assertIn("Doc 1", out)
        self.assertNotIn("Doc 1 dup", out)
        self.assertIn("Doc 2", out)
        self.assertIn("Doc 3", out)
        self.assertIn("x" * 50 + "...", out)
        self.assertNotIn("x" * 55, out)

    def test_search_multi_round_robin_includes_third_query(self) -> None:
        searcher = KeenableSearcher(max_results=5, max_retries=1)
        q1 = [{"title": f"Q1-{i}", "url": f"https://example.com/q1/{i}", "description": "a"} for i in range(4)]
        q2 = [{"title": f"Q2-{i}", "url": f"https://example.com/q2/{i}", "description": "b"} for i in range(4)]
        q3 = [{"title": f"Q3-{i}", "url": f"https://example.com/q3/{i}", "description": "c"} for i in range(4)]
        with patch.object(searcher, "_search", side_effect=[q1, q2, q3]):
            out = searcher.search_multi(
                ["news", "official", "markets"],
                max_results_per_query=4,
                max_total_results=6,
            )
        self.assertIn("Q1-0", out)
        self.assertIn("Q2-0", out)
        self.assertIn("Q3-0", out)
        self.assertIn("- markets", out)

    def test_search_retries_on_429_then_succeeds(self) -> None:
        searcher = KeenableSearcher(max_retries=2)
        resp_429 = MagicMock(status_code=429, text="rate limited")
        resp_200 = MagicMock(status_code=200)
        resp_200.raise_for_status.return_value = None
        resp_200.json.return_value = {
            "results": [{"title": "Ok", "url": "https://example.com/ok", "description": "hi"}]
        }
        with (
            patch("integrations.keenable_searcher.requests.post", side_effect=[resp_429, resp_200]),
            patch("integrations.keenable_searcher.time.sleep"),
        ):
            items = searcher._search("test")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "Ok")


if __name__ == "__main__":
    unittest.main()
