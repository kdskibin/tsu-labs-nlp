import torch
from transformers import BertForMaskedLM, BertTokenizer

MODEL_NAME = "DeepPavlov/rubert-base-cased"
TARGETS = ("мыслью", "попыткой")
SENTENCE = "Он рассмотривал эту идею всего лишь тщетной [MASK]."


def show_predictions(tokenizer, model, device, sentence):
    inputs = tokenizer(sentence, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}

    mask_index = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero().item()
    with torch.no_grad():
        logits = model(**inputs).logits

    probabilities = logits[0, mask_index].softmax(dim=-1)
    top_probabilities, top_ids = probabilities.topk(10)

    print(sentence)
    for rank, (token_id, probability) in enumerate(zip(top_ids.tolist(), top_probabilities.tolist()), start=1):
        word = tokenizer.decode([token_id]).strip()
        print(f"{rank:2}. {word:<10} {probability:.4f}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForMaskedLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    show_predictions(tokenizer, model, device, SENTENCE)