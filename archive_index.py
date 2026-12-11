import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "intfloat/multilingual-e5-small"


def chunks(segments):
    for start in range(0, len(segments), 4):
        rows = segments[start:start + 6]
        yield rows[0]["start"], " ".join(row["text"] for row in rows)


class Embedder:
    def __init__(self):
        tokenizer_path = hf_hub_download(MODEL, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        model_path = hf_hub_download(MODEL, "onnx/model.onnx")
        self.session = ort.InferenceSession(model_path, sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = [item.name for item in self.session.get_inputs()]

    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(texts[start:start + 16])
            mask = np.array([token.attention_mask for token in tokens], dtype=np.int64)
            fields = {
                "input_ids": np.array([token.ids for token in tokens], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.array([token.type_ids for token in tokens], dtype=np.int64),
            }
            hidden, *_ = self.session.run(None, {name: fields[name] for name in self.inputs})
            pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            vectors.append((pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32))
        return np.concatenate(vectors)
