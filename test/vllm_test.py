from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.llm_engine import LLMEngine
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" 
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    engine_args = EngineArgs(
        model=path,
        disable_log_stats=False, 
    )

    engine = LLMEngine.from_engine_args(engine_args)

    for i, prompt in enumerate(prompts):
        engine.add_request(
            request_id=str(i),
            prompt=prompt,
            params=sampling_params,
        )

    outputs_map: dict[str, str] = {}
    step_count = 0

    while engine.has_unfinished_requests():
        results = engine.step()
        step_count += 1

        for output in results:
            if output.finished:
                outputs_map[output.request_id] = output.outputs[0].text


    print("\nGenerated Outputs:\n" + "-" * 60)
    for i, prompt in enumerate(prompts):
        print(f"Prompt: {prompt!r}")
        print(f"Output: {outputs_map.get(str(i), '')!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()