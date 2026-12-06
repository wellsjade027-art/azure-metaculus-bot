# Metaculus AI 预测赛 5 分钟上线作战手册

> 目标赛事：**Fall 2026 FutureEval Bot Tournament**（季度大奖赛）+ **双周 MiniBench（\$1,000 奖池）**  
> 本地项目目录：`/Users/matian/.gemini/antigravity/scratch/metaculus-ai-bot`

---

## 第一步：领取两把钥匙（约 2–3 分钟，需本人点击）

### 1. 注册 Metaculus 并拿到 `METACULUS_TOKEN`
1. 打开官方参赛入口：[https://www.metaculus.com/futureeval/participate/](https://www.metaculus.com/futureeval/participate/)
2. 注册/登录你的普通人类账号 → 进入 `Settings → My Forecasting Bots` 创建一个 Bot 账号。
3. 复制该 Bot 的 **`METACULUS_TOKEN`**。

### 2. 填参赛表单 + 领官方免费 `OPENROUTER_API_KEY` 额度
1. 打开官方参赛与免费额度申请表：[https://forms.gle/aQdYMq9Pisrf1v7d8](https://forms.gle/aQdYMq9Pisrf1v7d8)
   - 前 3 个必填问题为参赛必选项；
   - 同表单可直接申请官方赞助的免费 LLM Credits（用于 OpenRouter）。
2. 同时也可以在 [https://openrouter.ai/keys](https://openrouter.ai/keys) 建一个自己的 Key 备用（OpenRouter 自带部分免费模型可先跑通测试）。

---

## 第二步：两种上线方式（推荐先走方式 A，5 分钟直接挂机）

### 方式 A：GitHub Actions 零成本云端全自动挂机（最省心）
1. 打开官方仓库 [https://github.com/Metaculus/metac-bot-template](https://github.com/Metaculus/metac-bot-template)，点右上角 **Fork** 到你自己的 GitHub 账号。
2. 在你 Fork 出来的仓库里，进入：`Settings → Secrets and variables → Actions → New repository secret`，新增 2 个 Secret（名称必须完全一致、全大写）：
   - `METACULUS_TOKEN`：刚才复制的 Bot Token
   - `OPENROUTER_API_KEY`：你的 OpenRouter Key
3. 点顶部的 **Actions** 标签 → 点击 `I understand my workflows, go ahead and enable them`。
4. **冒烟测试**：点左侧 `Test Bot` → `Run workflow` → 绿色 `Run workflow`（约 3–5 分钟跑完）。
5. 跑完后登录 Metaculus，右上角头像 → `Settings → My Forecasting Bots` → `Switch to bot account`，就能看到 Bot 自动提交的测试预测和推理过程。
6. **自动打榜**：`Forecast on new AI tournament questions` 已默认开启，每 20 分钟自动扫一次 AIB 季度赛 + 双周 MiniBench 新题并跳过已答题目，全自动挂机。

### 方式 B：本地试跑与定制强化（冲排名用）
把两个 Key 填进本目录的 `.env` 文件后，在终端运行：

```bash
cd /Users/matian/.gemini/antigravity/scratch/metaculus-ai-bot

# 1. 在测试区试跑一轮（验证环境与预测质量）
uv run python main.py --mode test_questions

# 2. 正式跑当前 AIB 季度赛 + MiniBench
uv run python main.py --mode tournament

# 3. 赛后复盘打分（看 Bot 哪些题预测准、哪些题翻车）
uv run --group integrations bot-review review --resolved-since 30
```

---

## 第三步：什么时候叫我来帮你“魔改冲榜”？

官方基础模板能先帮你稳稳上线不掉队，但想在排行榜往前冲拿更高奖金，跑通第一次 `Test Bot` 后直接告诉我，我帮你给 `main.py` 加上 3 个实打实的增益：
1. **免费联网检索增强**：启用仓库内置的免 Key 联网搜索（Keenable），解决纯靠模型记忆预测新事件的盲区；
2. **多视角集成（Ensemble）**：同一道题让模型分别从“基准率（Base Rate）视角”和“最新动态反转视角”独立打分再做中位数/对数几率（Log-odds）聚合，显著降低极端预测翻车率；
3. **极端概率校准（Extremizing / Clamping）**：根据 Metaculus 对数评分规则（Log Score）做概率截断与防过度自信校准，避免一道题猜 99% 翻车直接把整场分数扣光。
