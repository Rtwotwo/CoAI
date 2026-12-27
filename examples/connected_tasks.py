"""Co-create AI. Connect Tasks. Build a tiny offline parcel sorter on CPU.

One teammate can teach SmolVLM to read color and position. Another can
change the routing rule without retraining. Each word here is one token.
https://github.com/Rtwotwo/CoAI/blob/main/docs/smolvlm.md
https://github.com/Rtwotwo/CoAI/blob/main/docs/prepared_images.md
"""

from itertools import product

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits
from coai.models.vision_language.smolvlm import SmolVLMProcessor


QUESTIONS = {"color": 3, "side": 4}
COLORS = {5: "red", 6: "blue"}
SIDES = {7: "left", 8: "right"}


def parcel(color, side, top):
    """Draw an 8x8 parcel on one of two belts."""
    image = torch.zeros(3, 16, 16)
    channel = {"red": 0, "blue": 2}[color]
    x = {"left": 0, "right": 8}[side]
    image[channel, top:top + 8, x:x + 8] = 1
    return image


def train():
    """Supervise only the answer token. Reserve top=4 for the demo."""
    config = AutoConfig.for_model("smolvlm")
    rows, answers = [], []
    for color, side, top in product(COLORS, SIDES, (2, 6)):
        image = parcel(COLORS[color], SIDES[side], top)
        rows.extend(([image, [QUESTIONS["color"]]], [image, [QUESTIONS["side"]]]))
        answers.extend(([color], [side]))
    batch = SmolVLMProcessor(config)(rows, answers=answers)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = AutoModelForImageTextToText.from_config(config)
        steps = 40
        for step in range(steps):
            model.zero_grad(set_to_none=True)
            loss = model.loss(**batch)
            if step == 0:
                initial = loss.item()
            loss.backward()
            # Full-batch signSGD with linear decay. https://arxiv.org/abs/1802.04434
            lr = 0.004 * (1 - step / steps)
            with torch.no_grad():
                for weight in model.parameters():
                    weight.add_(weight.grad.sign(), alpha=-lr)
    print(f"SmolVLM trained from scratch in {steps} steps. Loss {initial:.3f} -> {loss.item():.3f}")
    return model.eval()


def route(color, side):
    """Apply the warehouse team's rule to the two predictions."""
    destination = {"red": "inspection", "blue": "dispatch"}[color]
    return f"Move the parcel from the {side} belt to {destination}."


def sort_parcel(model, image):
    server = ContinuousBatcher(
        model, ContinuousLimits(1 << 20, max_active=2, resident_bytes=1 << 16),
        decode_backend="paged", page_size=4, plan_on_cpu=True, share_prefix_pages=True,
        reuse_image_spans=True, share_queued_images=True, batch_vision=True,
        direct_suffix=True, max_prepared_image_bytes=1 << 20,
    )
    handle = server.prepare_image(image, namespace="warehouse")
    # The four image tokens fill one KV page before the questions diverge.
    for task, prompt in QUESTIONS.items():
        server.submit(task, [handle, [prompt]], namespace="warehouse", max_new_tokens=1)
    queued = server.queued_image_info()
    events = {event.request_id: event for event in server.step()}
    server.clear_namespace("warehouse")
    color = COLORS[events["color"].token_id]
    side = SIDES[events["side"].token_id]
    print(f"{queued.requests} questions share {queued.images} image. "
          f"The second reused {events['side'].matched_tokens} image KV tokens.")
    print(f"Model predictions: color={color}, side={side}")
    return route(color, side)


def main():
    print("Co-create AI. Connect Tasks.")
    model = train()
    image = parcel("blue", "right", top=4)
    instruction = sort_parcel(model, image)
    print("Local rule:", instruction)


if __name__ == "__main__":
    main()
