"""Model choices in one place, so a model can be swapped with a one-line change."""

# Groq's free-tier limits apply per model, so each agent uses its own model.
PLANNER_MODEL = "openai/gpt-oss-20b"
ANALYST_MODEL = "openai/gpt-oss-120b"
REPORTER_MODEL = "qwen/qwen3.8-27b"
