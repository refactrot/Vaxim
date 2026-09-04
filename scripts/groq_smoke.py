"""Manual Groq smoke test; intentionally not executed during pytest collection."""


def main() -> None:
    from dotenv import load_dotenv
    from groq import Groq

    load_dotenv()

    client = Groq()
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hello."}],
        temperature=1,
        max_completion_tokens=2048,
        top_p=1,
        reasoning_effort="medium",
        stream=True,
        stop=None,
    )
    for chunk in completion:
        print(chunk.choices[0].delta.content or "", end="")


if __name__ == "__main__":
    main()
