"""Model choices in one place, so a model can be swapped with a one-line change."""

# Groq's free-tier limits apply per model, so each agent uses its own model.
PLANNER_MODEL = "openai/gpt-oss-20b"
ANALYST_MODEL = "openai/gpt-oss-120b"
REPORTER_MODEL = "openai/gpt-oss-120b"
# Groq constrains the reply to the JSON schema; tool calling failed on long inputs with gpt-oss-20b.
STRUCTURED_OUTPUT_METHOD = "json_schema"
