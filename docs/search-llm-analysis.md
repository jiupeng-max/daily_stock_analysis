# 情报搜索与 LLM 分析模块导读

> 目标：帮助快速理解 `search_service.py` 和 `analyzer.py` 在项目中的作用、调用关系、关键逻辑与排错思路。

---

## 1. 这两块在系统里是做什么的？

在 `main.py` 的单股分析流程中，核心顺序是：

1. 先拿技术数据（K线、均线、量比、筹码等）
2. 再补充“近7天情报”（新闻、风险、业绩预期）→ `search_service.py`
3. 最后把“技术面 + 情报面”喂给大模型，输出结构化决策仪表盘 JSON → `analyzer.py`

简化理解：

- `search_service.py`：负责“找信息”
- `analyzer.py`：负责“做判断并输出可执行结论”

---

## 2. `search_service.py` 详解（情报搜索模块）

## 2.1 核心用途

这个模块解决的是：**LLM 本身可能不掌握最新消息**，所以在调用 LLM 前，先把最近新闻和事件搜索出来，作为上下文增强输入。

---

## 2.2 关键数据结构

### `SearchResult`
- 单条搜索结果
- 字段：`title`、`snippet`、`url`、`source`、`published_date`

### `SearchResponse`
- 一次搜索的响应结果
- 字段：`query`、`results`、`provider`、`success`、`error_message`、`search_time`
- `to_context()` 可转为 LLM 友好的文本上下文

---

## 2.3 架构设计

模块用了“统一接口 + 多引擎实现”模式：

- `BaseSearchProvider`（抽象基类）
- `BochaSearchProvider`
- `TavilySearchProvider`
- `SerpAPISearchProvider`
- `SearchService`（统一编排入口）

好处是：调用方不关心底层是哪家搜索引擎，只拿统一返回结构。

---

## 2.4 关键机制

### 1) 多 Key 轮询与降级

`BaseSearchProvider` 内部有：

- `_get_next_key()`：轮询 key
- `_record_success()` / `_record_error()`：记录 key 健康度
- 单个 key 连续错误过多会临时跳过

这可以降低单 key 限流/失效带来的整体失败率。

### 2) 多引擎故障转移

`SearchService.search_stock_news()` 会按优先级依次尝试引擎（通常 Bocha → Tavily → SerpAPI），前一个失败就自动切换下一个。

### 3) 多维情报搜索

`search_comprehensive_intel()` 不是只搜一次，而是分维度搜索：

- `latest_news`：最新动态
- `risk_check`：风险事件（减持/处罚/利空）
- `earnings`：业绩预期（年报预告/快报）

然后用 `format_intel_report()` 组装成统一“情报报告文本”供 LLM 使用。

---

## 2.5 在主流程中的位置

在 `main.py` 的 `StockAnalysisPipeline.analyze_stock()` 中：

- 先获取股票名、实时行情、筹码、趋势评分
- 再调用：
  - `search_service.search_comprehensive_intel(...)`
  - `search_service.format_intel_report(...)`
- 生成 `news_context`，传入 LLM 分析器

所以这块是 **LLM 的输入增强层**。

---

## 3. `analyzer.py` 详解（LLM 分析模块）

## 3.1 核心用途

把“结构化技术数据 + 情报文本”转换为可执行建议，输出统一的 `AnalysisResult`，核心是 `dashboard` 字段（决策仪表盘 JSON）。

---

## 3.2 关键对象

### `AnalysisResult`

是最终分析结果对象，包含：

- 核心决策：`sentiment_score`、`trend_prediction`、`operation_advice`
- 决策仪表盘：`dashboard`（核心结论、数据透视、作战计划等）
- 解释性内容：`risk_warning`、`buy_reason`、`news_summary` 等

### `GeminiAnalyzer`

并不只支持 Gemini。策略是：

1. 优先 Gemini
2. Gemini 不可用或连续失败时，切到 OpenAI 兼容 API

---

## 3.3 关键流程（`analyze()`）

`analyze()` 的主要步骤：

1. 请求前延迟（防限流）
2. 组装 Prompt（`_format_prompt`）
3. 调用模型（`_call_api_with_retry`）
4. 解析输出 JSON（`_parse_response`）
5. 返回 `AnalysisResult`

---

## 3.4 模型可用性与兜底策略

初始化时：

- 有 `GEMINI_API_KEY` 且有效：尝试 `_init_model()`
- Gemini 初始化失败：尝试 `_init_openai_fallback()`
- Gemini 未配置：直接尝试 OpenAI 兼容 API

调用时（重点）：

- `429/限流` 会指数退避重试
- 重试中段可切 Gemini 备选模型
- Gemini 全失败后，自动降级 OpenAI 兼容 API

这保证了“尽量出结果”，不是一次失败就中断。

---

## 3.5 为什么要强制 JSON 输出？

`SYSTEM_PROMPT` 强制要求输出完整 JSON 仪表盘，目的是：

- 下游通知层容易渲染（微信/飞书/Telegram）
- 便于做结构化提取（例如只取买点、止损位、风险警报）
- 便于后续回测和统计

如果模型输出不规范，`_parse_response()` 会尝试：

1. 去掉代码块包裹（```json）
2. 提取最外层 `{...}`
3. 修复常见 JSON 错误（尾逗号、布尔大小写等）
4. 仍失败时降级走文本提取 `_parse_text_response()`

---

## 4. 两模块如何协同（建议按这个顺序看源码）

建议阅读顺序：

1. `main.py` 里 `analyze_stock()`：看整体编排
2. `search_service.py`：
   - `SearchService.search_comprehensive_intel`
   - `SearchService.format_intel_report`
3. `analyzer.py`：
   - `GeminiAnalyzer.analyze`
   - `_format_prompt`
   - `_call_api_with_retry`
   - `_parse_response`

可以用下面的流程图理解：

```mermaid
flowchart TD
    A[数据库/行情/筹码/趋势数据] --> B[SearchService 多维搜索]
    B --> C[news_context 情报文本]
    A --> D[GeminiAnalyzer._format_prompt]
    C --> D
    D --> E[_call_api_with_retry]
    E --> F[_parse_response]
    F --> G[AnalysisResult + dashboard JSON]
    G --> H[Notification 多渠道推送]
```

---

## 5. 典型输入/输出（简化示例）

### 输入给 LLM（概念上）

- 技术面：MA5/MA10/MA20、乖离率、量比、换手率
- 筹码：获利比例、集中度、平均成本
- 情报：风险事件、利好催化、业绩预期

### 输出（简化）

```json
{
  "sentiment_score": 72,
  "trend_prediction": "看多",
  "operation_advice": "买入",
  "dashboard": {
    "core_conclusion": {
      "one_sentence": "缩量回踩MA5支撑，可分批低吸",
      "position_advice": {
        "no_position": "回踩MA5附近分两笔建仓",
        "has_position": "继续持有，跌破止损位减仓"
      }
    },
    "battle_plan": {
      "sniper_points": {
        "ideal_buy": "xx.xx",
        "stop_loss": "xx.xx",
        "take_profit": "xx.xx"
      }
    }
  }
}
```

---

## 6. 排错建议（实战）

### 搜索结果总是空

优先检查：

- `BOCHA_API_KEYS` / `TAVILY_API_KEYS` / `SERPAPI_API_KEYS` 是否配置
- 日志中 provider 错误信息（是否 401/429）
- 查询词是否过于硬编码时间词（比如固定到某年某月）

### LLM 输出非 JSON

优先检查：

- 模型是否切到了兼容性较差的备选
- Prompt 是否过长导致截断
- 查看 `analyzer.py` 的 DEBUG 日志里原始响应

### LLM 经常超时/429

可调整：

- `GEMINI_REQUEST_DELAY`
- `GEMINI_MAX_RETRIES`
- `GEMINI_RETRY_DELAY`
- 并发数 `MAX_WORKERS`

---

## 7. 一句话总结

- `search_service.py` 的价值：让分析“跟上最新信息”，降低纯技术面误判。
- `analyzer.py` 的价值：把复杂输入统一收敛为结构化“决策仪表盘”，并通过重试/降级机制提高可用性。

