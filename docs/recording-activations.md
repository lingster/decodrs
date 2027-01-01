# Recording Qwen4 activations

```bash
echo '{"text": "The Eiffel Tower is in Paris."}' > docs.jsonl
cargo run --release -p decodrs-engine --example q4_record -- \
    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf docs.jsonl acts --layers 10,20,30
python3 tools/trace_viewer/server.py acts        # browser; needs numpy
python3 tools/view_activations.py acts --doc 0   # terminal; needs numpy and safetensors
```

The browser viewer listens on `127.0.0.1:8090`. From another machine, run
`ssh -L 8090:127.0.0.1:8090 SERVER` and open <http://127.0.0.1:8090>. Its tabs:

| Tab | Shows |
|---|---|
| Tokens | the text coloured by activation size, one dimension, similarity to a selected token, or experts in use |
| Layers | layer by token heatmap of activation size, or of change since the previous recorded layer |
| Experts | layer by expert heatmap of routing share, the tokens behind each expert, and balance per layer |
| Search | tokens most similar to the selected one, or highest and lowest on a dimension, over all documents |

Input is one document per line, `{"text": ...}` or `{"ids": [...]}`. Output is safetensors shards
with `L{block}.{point}` `[rows][width]`, plus `token`, `doc` (the input line, from 0) and `pos`.
`tokens.json` holds the text of each token id used. An existing shard is never overwritten: use a new
directory per recording.

| Point | Width | What |
|---|---|---|
| `hc_mixed_attn` | n_embd | what the block's attention or GDN reads: the 4 streams normed, gated and averaged |
| `attn_out` | n_embd | attention or GDN output |
| `hc_mixed_ffn` | n_embd | what the MoE reads |
| `moe_ids`, `moe_wts` | experts per token | chosen experts and their weights, highest first |
| `streams_in` | 4 x n_embd | the residual streams entering the block |
| `streams_out` | 4 x n_embd | the streams after the last block (last block only) |
| `ple_out` | 4 x n_embd | the streams after the n-gram block (that block only) |

The MoE's summed output is not available: it is folded into the next mixer and never stored.
For traces of the model answering coding prompts, see `evals/README.md`.
From code, use `qwen4::record::Recorder` with `Qwen4Batch::set_trace` and `set_trace_filter`.
Only requested points are downloaded, but pass replay is off while a trace is set.
