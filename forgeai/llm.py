import json
import re
import time

from groq import Groq

from forgeai.config import GROQ_API_KEY, LLM_MODEL


client = Groq(api_key=GROQ_API_KEY)


def call_llm(
    system_prompt,
    user_prompt,
    temperature=0.2,
    max_tokens=4096,
):
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    content = response.choices[0].message.content

    if content is None:
        return ""

    return content.strip()


def extract_json(text):
    """
    Extract JSON object or array from an LLM response.
    """

    if not text:
        raise ValueError(
            "LLM returned an empty response."
        )

    text = text.strip()

    # Remove markdown fences
    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    # Direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find JSON object
    object_start = text.find("{")
    object_end = text.rfind("}")

    if (
        object_start != -1
        and object_end != -1
        and object_end > object_start
    ):
        candidate = text[
            object_start:object_end + 1
        ]

        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Find JSON array
    array_start = text.find("[")
    array_end = text.rfind("]")

    if (
        array_start != -1
        and array_end != -1
        and array_end > array_start
    ):
        candidate = text[
            array_start:array_end + 1
        ]

        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(
        "Could not parse JSON from LLM response:\n"
        + text[:1500]
    )


def call_llm_json(
    system_prompt,
    user_prompt,
    temperature=0.1,
    max_tokens=4096,
    retries=3,
):
    """
    Call LLM and enforce JSON output.

    If malformed/empty JSON is returned,
    automatically retry with stricter instructions.
    """

    last_error = None
    last_response = ""

    for attempt in range(
        1,
        retries + 1,
    ):

        if attempt == 1:
            retry_prompt = user_prompt
        else:
            retry_prompt = f"""
{user_prompt}

IMPORTANT RETRY INSTRUCTION:

Your previous response could not be parsed.

Return ONLY valid JSON.

Do not include:
- markdown
- ```json fences
- explanations before JSON
- explanations after JSON

Your entire response must begin with {{ or [
and end with }} or ].
"""

        try:
            response = call_llm(
                system_prompt=system_prompt,
                user_prompt=retry_prompt,
                temperature=(
                    temperature
                    if attempt == 1
                    else 0
                ),
                max_tokens=max_tokens,
            )

            last_response = response

            if not response:
                raise ValueError(
                    "LLM returned empty content."
                )

            return extract_json(response)

        except ValueError as error:
            last_error = error

            print(
                f"JSON parsing failed "
                f"(attempt {attempt}/{retries})."
            )

            if last_response:
                print(
                    "Response preview:",
                    last_response[:300],
                )
            else:
                print(
                    "Response was empty."
                )

            if attempt < retries:
                time.sleep(1)

    raise ValueError(
        "LLM failed to return valid JSON "
        f"after {retries} attempts. "
        f"Last error: {last_error}"
    )