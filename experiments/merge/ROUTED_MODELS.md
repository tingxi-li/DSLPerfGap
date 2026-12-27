# Real expert routing and the small-batch cutoff

Two external networks with weights new to this experiment. See ROUTING.md
for the pair definitions. These settings were chosen from model configs
and code. The public PR measurements, Qwen and OLMoE CPU shapes are known.
No timings in this test are available at design. Both comparisons cover
the same small-token change at different points in one project lineage.

* [OLMoE 1B–7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924) has
  16 blocks, 64 experts and top-8. [Qwen1.5 MoE A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B)
  uses 24 blocks, 60 experts and top-4 plus a shared expert. Retain the
  Transformers 4.55.4 architecture, attention, shared experts, gates and
  logit computation. Pack existing BF16 gate/up and down matrices exactly
  into their two original vLLM layouts. Preserve the existing softmax,
  top-k and rounding to BF16, then pass FP32 weights and INT32 IDs. Test
  only local computation, with no tensor or expert parallelism.
* Batch 1 to one past each model's direct-path threshold. Use the exact
  LM.md and decode_step.py GovReport windows of 128 existing tokens and
  one new token. When batch >1, compare independent windows to copies of
  the first sequence and a common 128-token prefix with each row's own
  final token. Retain accidental repeats. The latter two are interventions.
  They do not estimate observed frequencies, real traffic or scheduler
  behavior. Count actual distinct expert IDs per layer and request in
  the baseline. Never count a repeated row as an independent request.
* Use each pair's all-old cached prefix, change only the final step, and
  poison the overwritten position before validation. Use exact pair
  equality at logits and isolated calls, report the same top-1 test and
  relative L2 vs the original stock block implementation on the same prefix.
  The stock path is a reference and excluded from timing. Include PyTorch
  expert-only checks on selected inputs against FP32 as in ROUTING.md.
  A difference between BF16 implementations and stock is not a pair failure.
* Trace each layer's actual inputs. Replay the routed experts alone for
  all sites, after scratch fill and immediate repeat. Use timed graphs for
  all-old, old A/A and all-new on individual sites. Use old, A/A, first
  site, first quarter, half and all on the complete single-step model.
  Also force both choices across the network in the changed version, to
  compare the automatic change with the alternative at fixed input. Include
  7 paired synchronized eager wall calls per request on the boundary with
  independent or duplicate rows, comparing old, A/A and all. No compilation,
  initialization, tokenization, prefix, sampling or scheduling in timings.
* Use SITES.md with three new processes and six independent batches per
  setting and process, 31 blocks per local signature and 11 on the whole
  graph. Report all A/A values. Count a model effect only if both held-out
  request-cluster intervals clear the +1% or -1% boundary and A/A is
  within 1%. Test equal-budget local predictors based on the first sites
  versus a uniform site or site with the fewest unique experts (per setting
  mean on pass 0). Examine whether the same dimensions at each site
  explain disparate costs. Do not turn this observation into an independent
  testing technique. No model or shape enters the PR denominator.
