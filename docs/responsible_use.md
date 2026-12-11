# Limitations & Responsible Use

## Limitations
- Transcripts are text-only and written, not real speech: no disfluencies, ASR errors, overlap or accents unless prompted.
- LLM output can drift toward generic, polite phrasing, so linguistic diversity may be lower than real customers.
- The fictional NovaHome domain may not transfer to other products; retrain/regenerate for a new domain.
- Intent labels come from the generation prompt, not human annotation. Automated checks (cross-validated classifier) only
  catch some mislabels.
- Mock mode (offline) is template-based and must not be used as evidence of model quality.

## Validation requirements
- Manually review a random sample (suggest >= 5%) per intent before training.
- Review all samples in `suspected_mislabeled` of the quality report.
- Evaluate any classifier trained on this data against a **real, human-labeled** test set before deployment.

## Privacy
- All names, emails (@example.com), order IDs and amounts are invented. The pipeline flags phone, SSN, card-like numbers
  and non-example emails as possible PII.
- Do not paste real customer transcripts into prompts; if real data is used as seed examples, anonymize it first.

## Responsible use recommendations
- Label the dataset as synthetic in any model card or report.
- Monitor for demographic stereotypes in names/personas and balance them when extending the config.
- Keep the generation seed, model name and prompt version for reproducibility (see `*_generation_log.json`).
- Use synthetic data to supplement, not replace, real data once it becomes available.
