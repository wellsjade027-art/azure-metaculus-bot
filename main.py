import argparse
import asyncio
import json
import logging
import math
import os
import re
import statistics
from datetime import datetime, timezone
from typing import Literal

import dotenv
import numpy as np

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    RefreshingBucketRateLimiter,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from integrations.keenable_searcher import KeenableSearcher

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


ENSEMBLE_PERSONAS: tuple[tuple[str, str], ...] = (
    (
        "Base-Rate & Criteria Auditor",
        clean_indents(
            """
            Your assigned analytical lens is **Outside View / Base-Rate & Criteria Auditor**.
            - First, audit the exact resolution criteria: official source URL/agency, metric scope, numerator/denominator, subset vs total (never conflate a sub-agency or partial figure with a total), GAAP vs Non-GAAP, units, and exact UTC time window.
            - Anchor heavily on the current observed operating rate or level and historical reference classes.
            - For count, rate, or threshold questions over a bounded window (e.g., "at least K incidents in 7 days" or "value above X"), compute an explicit rough quantitative estimate (e.g., recent weekly rate lambda, Poisson tail P(X >= K), or recent mean +/- observed volatility) instead of relying on prose intuition.
            """
        ),
    ),
    (
        "Live-Signal & Market Consensus Analyst",
        clean_indents(
            """
            Your assigned analytical lens is **Inside View / Live-Signal & Market Consensus Analyst**.
            - Prioritize the freshest dated developments, confirmed schedules, pending official votes/releases, and concrete catalysts between now and the close/resolution date.
            - Explicitly check the research for external prediction-market odds (Polymarket, Kalshi, Manifold, Metaculus) or Wall Street / expert consensus estimates. Treat them as informative priors and explain concretely what newer evidence justifies moving above or below them.
            - Verify publication dates of every key source so you do not treat stale news as the latest state.
            """
        ),
    ),
    (
        "Red-Team & Calibration Auditor",
        clean_indents(
            """
            Your assigned analytical lens is **Red-Team & Calibration Auditor**.
            - Run a brief premortem on the most obvious narrative: how could the consensus or headline impression be wrong?
            - Actively check for common LLM forecasting traps: (1) mistaking a peacetime/historical default for the status quo during an active regime shift or escalation, (2) conflating a sub-series with the exact resolution metric, (3) base-rate neglect, (4) ignoring mean reversion after a one-off spike vs ignoring persistence during an ongoing campaign, and (5) overly narrow numeric tails or cowardly hedging toward 35-50% when evidence clearly leans one way.
            - Ensure your final probability or distribution is properly calibrated for a log scoring rule.
            """
        ),
    ),
)


def parse_search_queries(raw_text: str, fallback_query: str, max_queries: int = 3) -> list[str]:
    """Parse a JSON array of search query strings from LLM output with safe fallback."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    candidates: list[str] = []
    json_payload = cleaned
    if not json_payload.startswith("["):
        match = re.search(r"\[.*\]", json_payload, flags=re.DOTALL)
        if match:
            json_payload = match.group(0)

    try:
        parsed = json.loads(json_payload)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, str):
                    q = item.strip()
                    if q and q not in candidates:
                        candidates.append(q)
                    if len(candidates) >= max_queries:
                        break
    except (json.JSONDecodeError, TypeError):
        pass

    if not candidates:
        return [fallback_query]
    return candidates


class RateLimitedLlm(GeneralLlm):
    _shared_limiter = RefreshingBucketRateLimiter(capacity=1, refresh_rate=0.18)

    async def invoke(self, prompt: str) -> str:
        await self._shared_limiter.wait_till_able_to_acquire_resources(1)
        return await super().invoke(prompt)


class FallbackDashScopeLlm(GeneralLlm):
    _shared_limiter = RefreshingBucketRateLimiter(capacity=3, refresh_rate=0.6)
    _exhausted_models: set[str] = set()
    _ALWAYS_THINKING_PREFIXES: tuple[str, ...] = ("glm-5",)
    _NO_TEMPERATURE_PREFIXES: tuple[str, ...] = ("kimi-",)
    _EXHAUSTION_MARKERS: tuple[str, ...] = (
        "quota",
        "arrearage",
        "allocationquota",
        "freetier",
        "insufficient",
        "model_not_found",
        "does not exist",
        "402",
        "404",
    )

    @classmethod
    def _requires_thinking(cls, model_name: str) -> bool:
        return model_name.lower().startswith(cls._ALWAYS_THINKING_PREFIXES)

    @classmethod
    def _is_hard_exhaustion_error(cls, err: Exception) -> bool:
        msg = str(err).lower()
        return any(marker in msg for marker in cls._EXHAUSTION_MARKERS)

    def _build_call_kwargs(self, model_name: str) -> dict:
        kwargs = dict(self._extra_kwargs)
        if model_name.lower().startswith(self._NO_TEMPERATURE_PREFIXES):
            kwargs.pop("temperature", None)
        if self._requires_thinking(model_name):
            kwargs["timeout"] = max(kwargs.get("timeout") or 0, self._thinking_timeout)
        elif self._disable_thinking:
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body["enable_thinking"] = False
            kwargs["extra_body"] = extra_body
        return kwargs

    def __init__(
        self,
        models: list[str],
        api_key: str,
        api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        disable_thinking: bool = False,
        thinking_timeout: float | int = 180,
        **kwargs,
    ):
        if not models:
            raise ValueError("FallbackDashScopeLlm requires at least one model")
        self._fallback_models = list(models)
        self._api_key = api_key
        self._api_base = api_base
        self._disable_thinking = disable_thinking
        self._thinking_timeout = thinking_timeout
        self._extra_kwargs = dict(kwargs)
        self.last_used_model: str = self._fallback_models[0]
        init_kwargs = self._build_call_kwargs(self._fallback_models[0])
        super().__init__(
            model=f"openai/{self._fallback_models[0]}",
            api_key=api_key,
            api_base=api_base,
            **init_kwargs,
        )

    async def invoke(self, prompt: str) -> str:
        await self._shared_limiter.wait_till_able_to_acquire_resources(1)
        available = [m for m in self._fallback_models if m not in self._exhausted_models]
        exhausted = [m for m in self._fallback_models if m in self._exhausted_models]
        ordered = available + exhausted if available else list(self._fallback_models)

        last_err: Exception | None = None
        for m in ordered:
            try:
                if m == self._fallback_models[0]:
                    res = await super().invoke(prompt)
                else:
                    call_kwargs = self._build_call_kwargs(m)
                    candidate = GeneralLlm(
                        model=f"openai/{m}",
                        api_key=self._api_key,
                        api_base=self._api_base,
                        **call_kwargs,
                    )
                    res = await candidate.invoke(prompt)
                self.last_used_model = m
                return res
            except Exception as e:
                last_err = e
                if self._is_hard_exhaustion_error(e):
                    self._exhausted_models.add(m)
                    logger.warning(
                        f"DashScope model {m} marked exhausted ({type(e).__name__}: {e}); failing over..."
                    )
                else:
                    logger.warning(
                        f"DashScope model {m} failed ({type(e).__name__}: {e}); trying next fallback..."
                    )
        assert last_err is not None
        raise last_err


class FallTemplateBot2026(ForecastBot):
    """
    Upgraded AzureBot for the Fall 2026 FutureEval Bot Tournament & MiniBench:
    - Multi-query Keenable web search with URL deduplication
    - Heterogeneous multi-model + multi-persona ensemble (zero extra call count)
    - Postmortem-calibrated prompts (criteria/scope audit, regime-aware base rate, market consensus check)
    - Proper log-score aggregation (winsorized log-odds for binary, geometric mean for MC, mean CDF for numeric/date)
    """

    _max_concurrent_questions = 1
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 1

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._question_slot_counter: dict[int, int] = {}

    def _next_ensemble_slot(self, question: MetaculusQuestion) -> int:
        qid = id(question)
        slot = self._question_slot_counter.get(qid, 0)
        self._question_slot_counter[qid] = slot + 1
        return slot

    def _get_forecaster_slot_config(self, slot: int) -> tuple[GeneralLlm, str, str]:
        purpose = f"forecaster_{slot % 3}"
        if purpose in self._llms and self._llms[purpose] is not None:
            llm = self.get_llm(purpose, "llm")
        else:
            llm = self.get_llm("default", "llm")
        persona_name, persona_instruction = ENSEMBLE_PERSONAS[slot % len(ENSEMBLE_PERSONAS)]
        return llm, persona_name, persona_instruction

    @staticmethod
    def _format_slot_reasoning(slot: int, persona_name: str, llm: GeneralLlm, reasoning: str) -> str:
        actual_model = getattr(llm, "last_used_model", getattr(llm, "model", "unknown"))
        header = f"[Ensemble Slot {slot + 1} | {persona_name} | model={actual_model}]"
        return f"{header}\n\n{reasoning}"

    ##################################### RESEARCH #####################################

    async def _generate_search_queries(self, question: MetaculusQuestion) -> list[str]:
        now_month_year = datetime.now(timezone.utc).strftime("%B %Y")
        criteria_snippet = (question.resolution_criteria or "")[:600]
        fine_print_snippet = (question.fine_print or "")[:400]
        prompt = clean_indents(
            f"""
            Generate exactly 3 complementary English web search queries to research this forecasting question as of {now_month_year}:
            1. Latest news and real-time developments (include "{now_month_year}" or the exact target date).
            2. Official resolution source, exact agency/metric definition, or recent historical baseline statistics from the resolution criteria.
            3. Prediction markets (Polymarket, Kalshi, Manifold, Metaculus) or analyst/expert consensus estimates.

            Question: {question.question_text}
            Resolution criteria: {criteria_snippet}
            Fine print: {fine_print_snippet}

            Return ONLY a valid JSON array of 3 concise search query strings. No explanation, no markdown.
            """
        )
        try:
            raw = await self.get_llm("parser", "llm").invoke(prompt)
            queries = parse_search_queries(raw, fallback_query=question.question_text, max_queries=3)
            logger.info(f"Generated Keenable queries for {question.page_url}: {queries}")
            return queries
        except Exception as e:
            logger.warning(f"Failed to generate search queries ({type(e).__name__}: {e}); using question text.")
            return [question.question_text]

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif researcher == "keenable":
                queries = await self._generate_search_queries(question)
                research = await KeenableSearcher().invoke_multi(
                    queries,
                    max_results_per_query=6,
                    max_total_results=12,
                    max_snippet_chars=1800,
                )
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### AGGREGATION #####################################

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        if not predictions:
            raise ValueError("Cannot aggregate empty list of predictions")
        if len(predictions) == 1:
            return predictions[0]

        if isinstance(question, BinaryQuestion):
            clamped = [max(0.01, min(0.99, float(p))) for p in predictions]  # type: ignore[arg-type]
            logits = [math.log(p / (1.0 - p)) for p in clamped]
            l_med = statistics.median(logits)
            winsorized = [max(l_med - 1.5, min(l_med + 1.5, lv)) for lv in logits]
            l_bar = sum(winsorized) / len(winsorized)
            pooled = 1.0 / (1.0 + math.exp(-l_bar))
            return max(0.01, min(0.99, pooled))  # type: ignore[return-value]

        if isinstance(question, MultipleChoiceQuestion):
            option_lists: list[PredictedOptionList] = predictions  # type: ignore[assignment]
            first_names = [opt.option_name for opt in option_lists[0].predicted_options]
            first_set = set(first_names)
            consistent = all(
                len(ol.predicted_options) == len(first_names)
                and {opt.option_name for opt in ol.predicted_options} == first_set
                for ol in option_lists
            )
            if not consistent:
                return await super()._aggregate_predictions(predictions, question)

            raw_geo: list[tuple[str, float]] = []
            for name in first_names:
                probs = [
                    opt.probability
                    for ol in option_lists
                    for opt in ol.predicted_options
                    if opt.option_name == name
                ]
                mean_log = sum(math.log(max(float(p), 0.005)) for p in probs) / len(probs)
                raw_geo.append((name, math.exp(mean_log)))

            total = sum(v for _, v in raw_geo)
            if total <= 0:
                return await super()._aggregate_predictions(predictions, question)
            normalized = [
                PredictedOption(option_name=name, probability=val / total)
                for name, val in raw_geo
            ]
            return PredictedOptionList(predicted_options=normalized)  # type: ignore[return-value]

        if isinstance(question, (NumericQuestion, DateQuestion)):
            try:
                dists: list[NumericDistribution] = predictions  # type: ignore[assignment]
                cdfs = [dist.get_cdf() for dist in dists]
                x_axis = [pt.value for pt in cdfs[0]]
                for cdf in cdfs[1:]:
                    if len(cdf) != len(x_axis) or any(
                        pt.value != x for pt, x in zip(cdf, x_axis)
                    ):
                        raise ValueError("X axis mismatch between CDFs")
                matrix = np.array(
                    [[pt.percentile for pt in cdf] for cdf in cdfs], dtype=float
                )
                mean_probs = np.mean(matrix, axis=0).tolist()
                mean_cdf = [
                    Percentile(value=x, percentile=p)
                    for x, p in zip(x_axis, mean_probs)
                ]
                return NumericDistribution.from_question(mean_cdf, question)  # type: ignore[return-value]
            except Exception as e:
                logger.warning(
                    f"Mean-CDF aggregation failed ({type(e).__name__}: {e}); falling back to default median CDF."
                )
                return await super()._aggregate_predictions(predictions, question)

        return await super()._aggregate_predictions(predictions, question)

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        slot = self._next_ensemble_slot(question)
        llm, persona_name, persona_instruction = self._get_forecaster_slot_config(slot)
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in a high-stakes forecasting tournament scored with a proper log scoring rule.

            {persona_instruction}

            Question:
            {question.question_text}

            Question background:
            {question.background_info}

            Resolution criteria (must be satisfied exactly):
            {question.resolution_criteria}

            {question.fine_print}

            Research gathered as of {today_utc}:
            {research}

            Current UTC time: {today_utc}.

            Before giving your probability, explicitly write:
            (a) **Time Remaining & Resolution Date**: Exact time left until close/resolution, and whether the event window is open, upcoming, or pending official release.
            (b) **Criteria & Metric-Scope Audit**: Check exact agency/source, numerator vs denominator, subset vs total (do not confuse partial series with the total metric), geographic bounds, and UTC window.
            (c) **Regime-Aware Base Rate**: Define the baseline using the *current observed operating rate or level* (NOT a peacetime "nothing happens" default). For count/rate/threshold questions (e.g., "at least K events in N days" or "above X"), show the quick arithmetic (e.g., recent weekly rate lambda, Poisson tail P(X >= K), or recent values vs threshold).
            (d) **Market / Expert Signals & Key Evidence**: Cite any prediction market odds (Polymarket, Kalshi, Manifold) or analyst consensus in the research, noting publication dates.
            (e) **Case for No** and **Case for Yes**: Concrete scenarios for both outcomes.
            (f) **Calibration Check**: Avoid uncalibrated extremes (>95% or <5%) without decisive evidence, and avoid cowardly hedging toward 35-50% when the current quantitative rate strongly favors one side.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(
            question, prompt, llm=llm, slot=slot, persona_name=persona_name
        )

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
        llm: GeneralLlm | None = None,
        slot: int = 0,
        persona_name: str = "Default",
    ) -> ReasonedPrediction[float]:
        active_llm = llm or self.get_llm("default", "llm")
        reasoning = await active_llm.invoke(prompt)
        annotated = self._format_slot_reasoning(slot, persona_name, active_llm, reasoning)
        logger.info(f"Reasoning for URL {question.page_url} (slot {slot + 1}): {annotated}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} (slot {slot + 1} | {persona_name}) with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=annotated)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        slot = self._next_ensemble_slot(question)
        llm, persona_name, persona_instruction = self._get_forecaster_slot_config(slot)
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in a high-stakes forecasting tournament scored with a proper log scoring rule.

            {persona_instruction}

            Question:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Research gathered as of {today_utc}:
            {research}

            Current UTC time: {today_utc}.

            Before answering, explicitly write:
            (a) **Time Remaining & Resolution Date**.
            (b) **Criteria & Option-Scope Audit**: Check exact definitions and any edge cases or catch-all options.
            (c) **Regime-Aware Base Rate & Leading Indicators**: Anchor on the current active regime/standings rather than stale historical defaults.
            (d) **Market / Expert Signals**: Note any prediction-market odds, polls, or consensus across the options, with source dates.
            (e) **Surprise / Tail Scenarios**: Account for plausible upsets; under log scoring, assigning 0% to a live option is catastrophic, so keep calibrated non-zero mass on plausible options while concentrating mass where evidence is strong.
            {self._get_conditional_disclaimer_if_necessary(question)}

            Ensure probabilities sum to 100%.
            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(
            question, prompt, llm=llm, slot=slot, persona_name=persona_name
        )

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
        llm: GeneralLlm | None = None,
        slot: int = 0,
        persona_name: str = "Default",
    ) -> ReasonedPrediction[PredictedOptionList]:
        active_llm = llm or self.get_llm("default", "llm")
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await active_llm.invoke(prompt)
        annotated = self._format_slot_reasoning(slot, persona_name, active_llm, reasoning)
        logger.info(f"Reasoning for URL {question.page_url} (slot {slot + 1}): {annotated}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} (slot {slot + 1} | {persona_name}) with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=annotated
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        slot = self._next_ensemble_slot(question)
        llm, persona_name, persona_instruction = self._get_forecaster_slot_config(slot)
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in a high-stakes forecasting tournament scored with a proper log scoring rule.

            {persona_instruction}

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Research gathered as of {today_utc}:
            {research}

            Current UTC time: {today_utc}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase strictly from there. Percentile 10 < Percentile 20 < Percentile 40 < Percentile 60 < Percentile 80 < Percentile 90.

            Before answering, explicitly write:
            (a) **Time Remaining & Release Date**.
            (b) **Criteria, Metric-Scope & Unit Audit**: Verify exact agency/source, GAAP vs Non-GAAP, subset vs total, sign, and unit conversion.
            (c) **Current Level & Trend Baseline**: Latest actual observed value and outcome if the active trend/run-rate continues.
            (d) **Expectations of Experts & Markets**: Analyst/consensus estimates, implied forward pricing, or historical surprise distribution (with dates).
            (e) **Tail Scenarios (Low & High)**: Concrete unexpected scenarios justifying the 10th and 90th percentiles.
            (f) **Calibration Check**: Set realistically wide 90/10 confidence intervals for unknown unknowns (do not over-narrow under log scoring).
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(
            question, prompt, llm=llm, slot=slot, persona_name=persona_name
        )

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
        llm: GeneralLlm | None = None,
        slot: int = 0,
        persona_name: str = "Default",
    ) -> ReasonedPrediction[NumericDistribution]:
        active_llm = llm or self.get_llm("default", "llm")
        reasoning = await active_llm.invoke(prompt)
        annotated = self._format_slot_reasoning(slot, persona_name, active_llm, reasoning)
        logger.info(f"Reasoning for URL {question.page_url} (slot {slot + 1}): {annotated}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} (slot {slot + 1} | {persona_name}) with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=annotated)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        slot = self._next_ensemble_slot(question)
        llm, persona_name, persona_instruction = self._get_forecaster_slot_config(slot)
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in a high-stakes forecasting tournament scored with a proper log scoring rule.

            {persona_instruction}

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Research gathered as of {today_utc}:
            {research}

            Current UTC time: {today_utc}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with an earlier date chronologically and then increase strictly from there (Percentile 10 < ... < Percentile 90).

            Before answering, explicitly write:
            (a) **Time Remaining & Active Deadlines**.
            (b) **Criteria & Event-Trigger Audit**: Verify exact event definition that triggers resolution.
            (c) **Current Pace & Base Rate**: Historical timeline durations for comparable events/approvals/releases.
            (d) **Expectations of Experts & Markets**: Official target dates, guidance, or market-implied timing (with dates).
            (e) **Tail Scenarios (Early & Late)**: Plausible reasons for unusually early or delayed resolution.
            (f) **Calibration Check**: Set realistically wide 90/10 intervals to account for schedule slips and unknown unknowns.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        return await self._date_prompt_to_forecast(
            question, prompt, llm=llm, slot=slot, persona_name=persona_name
        )

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
        llm: GeneralLlm | None = None,
        slot: int = 0,
        persona_name: str = "Default",
    ) -> ReasonedPrediction[NumericDistribution]:
        active_llm = llm or self.get_llm("default", "llm")
        reasoning = await active_llm.invoke(prompt)
        annotated = self._format_slot_reasoning(slot, persona_name, active_llm, reasoning)
        logger.info(f"Reasoning for URL {question.page_url} (slot {slot + 1}): {annotated}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} (slot {slot + 1} | {persona_name}) with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=annotated)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


def _rotate_models(models: list[str], shift: int) -> list[str]:
    if not models:
        return []
    offset = shift % len(models)
    return models[offset:] + models[:offset]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not publish forecasts to Metaculus and do not skip previously forecasted questions",
    )
    parser.add_argument(
        "--question-id",
        type=int,
        default=None,
        help="Forecast on a single Metaculus post ID instead of a whole tournament",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = not args.dry_run
    skip_previous = not args.dry_run
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    custom_llms = None
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if dashscope_key and dashscope_key not in ("REPLACE_ME", "your-api-key-here"):
        dashscope_base = os.getenv(
            "DASHSCOPE_API_BASE",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        default_models = [
            m.strip()
            for m in os.getenv(
                "DASHSCOPE_MODELS",
                "qwen4-max,deepseek-v4.1-flash-1214,glm-5.4,qwen4-35b-a3b",
            ).split(",")
            if m.strip()
        ]
        parser_models = [
            m.strip()
            for m in os.getenv(
                "DASHSCOPE_PARSER_MODELS",
                "deepseek-v4.1-flash-1214,qwen4-35b-a3b,qwen4-max,glm-5.4",
            ).split(",")
            if m.strip()
        ]
        forecasters = [
            FallbackDashScopeLlm(
                models=_rotate_models(default_models, i),
                api_key=dashscope_key,
                api_base=dashscope_base,
                disable_thinking=True,
                temperature=0.35,
                timeout=90,
                thinking_timeout=180,
                allowed_tries=1,
                max_retries=0,
            )
            for i in range(3)
        ]
        custom_llms = {
            "default": forecasters[0],
            "forecaster_0": forecasters[0],
            "forecaster_1": forecasters[1],
            "forecaster_2": forecasters[2],
            "summarizer": FallbackDashScopeLlm(
                models=parser_models,
                api_key=dashscope_key,
                api_base=dashscope_base,
                disable_thinking=True,
                temperature=0.2,
                timeout=60,
                thinking_timeout=150,
                allowed_tries=1,
                max_retries=0,
            ),
            "researcher": "keenable",
            "parser": FallbackDashScopeLlm(
                models=parser_models,
                api_key=dashscope_key,
                api_base=dashscope_base,
                disable_thinking=True,
                temperature=0.0,
                timeout=60,
                thinking_timeout=150,
                allowed_tries=1,
                max_retries=0,
            ),
        }
    elif gemini_key and gemini_key not in ("REPLACE_ME", "PASTE_YOUR_GEMINI_API_KEY_HERE"):
        gemini_model = os.getenv("GEMINI_MODEL", "gemini/gemini-3.5-flash-lite")
        custom_llms = {
            "default": RateLimitedLlm(
                model=gemini_model,
                temperature=0.45,
                timeout=60,
                allowed_tries=5,
            ),
            "summarizer": RateLimitedLlm(
                model=gemini_model,
                temperature=0.2,
                timeout=60,
                allowed_tries=5,
            ),
            "researcher": "keenable",
            "parser": RateLimitedLlm(
                model=gemini_model,
                temperature=0.0,
                timeout=60,
                allowed_tries=5,
            ),
        }

    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3 if custom_llms else 5,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=skip_previous,
        extra_metadata_in_explanation=True,
        llms=custom_llms,
    )

    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    client = MetaculusClient()
    if args.question_id is not None:
        question = client.get_question_by_post_id(args.question_id)
        report = asyncio.run(
            template_bot.forecast_question(question, return_exceptions=True)
        )
        forecast_reports = [report]
        footer_url = question.page_url
    elif run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports
        footer_url = TOURNAMENT_URLS.get(run_mode)
    elif run_mode == "metaculus_cup":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
        footer_url = TOURNAMENT_URLS.get(run_mode)
    elif run_mode == "test_questions":
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )
        footer_url = TOURNAMENT_URLS.get(run_mode)

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=footer_url,
    )
