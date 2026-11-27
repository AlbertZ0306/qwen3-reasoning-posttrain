# E1 冒烟（thinking 模式）— 已中止

中止原因：verl 的 apply_chat_template_kwargs 默认 {} → Qwen3 模板默认开启思考模式，
与 docs/PASS_RATE_METHODOLOGY.md 全部测量所用的 enable_thinking=False 不一致。
导致 max_response_length=6144 严重不足，response_length/clip_ratio 达 61.5%。

保留价值：thinking 模式下的 timing 基线（5 步实测）
  step=816s | gen=520s(64%) | update_actor=192s(24%) | ref+old_log_prob=100s | update_weights=2.9s
  response_length/mean=5237  clip_ratio=0.615
  actor/entropy=0.229(稳定)  pg_clipfrac=0.13%(过低)
  val MATH-500 mean@4: 71.4% -> 73.0%

详见 docs/EXPERIMENT_PLAN.md §0
