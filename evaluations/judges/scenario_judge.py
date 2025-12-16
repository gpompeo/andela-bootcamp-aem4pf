import json
from typing import Any, Dict, List
from langchain_core.messages import BaseMessage

from openai import OpenAI

from src.config import get_settings

# Retrieve settings once
settings = get_settings()

# Get ALL LLM parameters for the judge
all_judge_params = settings.get_llm_params("judge")

# Define known OpenAI client constructor arguments
OPENAI_CONSTRUCTOR_ARGS = {
    "api_key",
    "organization",
    "project",
    "base_url",
    "timeout",
    "max_retries",
    "default_headers",
    "default_query",
    "http_client",
}

# Separate OpenAI client constructor args from chat completion args
openai_client_args = {}
judge_llm_completion_params = {}
for key, value in all_judge_params.items():
    if key in OPENAI_CONSTRUCTOR_ARGS:
        openai_client_args[key] = value
    else:
        judge_llm_completion_params[key] = value

# Initialize the OpenAI client
judge_client = OpenAI(**openai_client_args)

JUDGE_SYSTEM_PROMPT = """
You are an expert evaluator for an AI-powered e-commerce chatbot. Your task is to assess the chatbot's performance in a given scenario based on a set of criteria.

You will be given the conversation history, the user's final input, the chatbot's actual full response (including any tool calls), and a JSON object of expected outcomes.

**Your Task:**

1.  Carefully review the chatbot's response in the context of the full conversation.
2.  Compare the chatbot's behavior against EACH criterion listed in the `expected_output`.
3.  Pay close attention to agent transitions, tool usage, and the content of the response.
4.  Determine if the chatbot's behavior meets the critical expectations. The chatbot does not need to match every single expectation to pass, but it must meet the overall goal of the scenario.
5.  Provide your verdict and a step-by-step reasoning in a JSON format. **Do not add any text before or after the JSON object.**

**Output Format:**

{
  "is_pass": boolean,
  "reasoning": "A concise, step-by-step explanation of your decision, referencing the criteria. Explain why it passed or where it failed.",
  "score": float
}
"""


def convert_messages_to_dict(messages: List[BaseMessage]) -> List[Dict]:
    """Converts a list of LangChain message objects to a list of dictionaries."""
    return [
        {
            "role": msg.type,
            "content": msg.content,
            "tool_calls": getattr(msg, "tool_calls", [])
        } for msg in messages
    ]


def format_evaluation_prompt(
    conversation_history: List[Dict[str, str]],
    user_input: str,
    actual_response: Dict[str, Any],
    expected_output: Dict[str, Any],
) -> str:
    """Formats the complete prompt for the judge LLM."""
    # Create a serializable copy of the actual response
    serializable_response = actual_response.copy()
    if "messages" in serializable_response:
        serializable_response["messages"] = convert_messages_to_dict(serializable_response["messages"])

    prompt = f"""
**Scenario Details:**

*   **Conversation History:**
    ```json
    {json.dumps(conversation_history, indent=2)}
    ```

*   **User's Final Input:**
    ```
    {user_input}
    ```

**Chatbot's Performance:**

*   **Actual Chatbot Response:**
    ```json
    {json.dumps(serializable_response, indent=2, default=str)}
    ```

**Evaluation Criteria:**

*   **Expected Outcome:**
    ```json
    {json.dumps(expected_output, indent=2)}
    ```

Based on all the information provided, please provide your evaluation in the specified JSON format.
"""
    return prompt


def evaluate_scenario(
    conversation_history: List[Dict[str, str]],
    user_input: str,
    actual_response: Dict[str, Any],
    expected_output: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Uses an LLM to judge the chatbot's performance in a scenario.

    Args:
        conversation_history: The history of the conversation.
        user_input: The final input from the user.
        actual_response: The actual response from the chatbot.
        expected_output: The expected output from the scenario.

    Returns:
        A dictionary containing the judge's verdict (is_pass, reasoning, score).
    """
    evaluation_prompt = format_evaluation_prompt(
        conversation_history=conversation_history,
        user_input=user_input,
        actual_response=actual_response,
        expected_output=expected_output,
    )

    try:
        # These are the parameters for client.chat.completions.create
        create_kwargs = judge_llm_completion_params.copy()

        # Ensure messages are passed correctly
        create_kwargs["messages"] = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": evaluation_prompt},
        ]
        # Always force JSON object response for the judge
        create_kwargs["response_format"] = {"type": "json_object"}

        # Ensure a default temperature if neither temperature nor reasoning_effort is provided in config
        if "temperature" not in create_kwargs and "reasoning_effort" not in create_kwargs:
            create_kwargs["temperature"] = 0.1 # Default if not specified by get_llm_params

        response = judge_client.chat.completions.create(
            **create_kwargs
        )

        verdict = json.loads(response.choices[0].message.content)
        # Basic validation of the judge's response
        if "is_pass" not in verdict or "reasoning" not in verdict or "score" not in verdict:
            raise ValueError("Judge's response is missing required keys.")

        return verdict

    except (json.JSONDecodeError, ValueError) as e:
        # If the judge fails to return valid JSON, we can't determine the outcome.
        # It's better to raise an error than to have a silent failure.
        return {
            "is_pass": False,
            "reasoning": f"Failed to get a valid evaluation from the judge LLM. Error: {e}",
            "score": 0.0,
            "error": True,
        }
    except Exception as e:
        return {
            "is_pass": False,
            "reasoning": f"An unexpected error occurred during evaluation: {e}",
            "score": 0.0,
            "error": True,
        }