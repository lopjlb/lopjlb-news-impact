"""One async sample from the free Inkling tier. Prints the reply, not the credential.

Inkling uses `tml_renderers` (H200k) rather than a Hugging Face tokenizer;
`sampling_client.get_tokenizer()` raises, so render with `tml_renderers.Inkling2`
(or `tinker_cookbook.tokenizer_utils.get_tokenizer`) and decode accordingly.
"""

from __future__ import annotations

import asyncio

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


async def main() -> None:
    service_client = tinker.ServiceClient(display_name="lopjlb-news-impact-smoke")
    sampling_client = await service_client.create_sampling_client(base_model=MODEL_ID)
    # effort=0 inserts "Thinking effort level: 0". Inkling 2 Mini still
    # writes a short thinking trace before the answer.
    renderer = Inkling2(effort=0)
    spans, _parser = renderer.render_for_completion(
        [
            chat.OpenAIMessage.from_openai_chat_dict(
                {"role": "user", "content": "Reply with the single word ok."}
            )
        ]
    )
    stop = renderer.stop()
    result = await sampling_client.sample(
        prompt=token_spans_to_tinker_model_input(spans),
        num_samples=1,
        sampling_params=tinker.types.SamplingParams(
            max_tokens=64,
            temperature=0,
            stop=stop if isinstance(stop, list) else None,
        ),
    )
    sequence = result.sequences[0]
    text = renderer.tokenizer.decode(sequence.tokens)
    print(f"model={MODEL_ID}")
    print(f"stop_reason={sequence.stop_reason}")
    print(f"completion_tokens={len(sequence.tokens)}")
    print(text.strip())


if __name__ == "__main__":
    asyncio.run(main())
