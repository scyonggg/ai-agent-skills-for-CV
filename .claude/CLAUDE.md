# AI Agent Skills — Claude Code Instructions

This repository is a collection of domain-specific skill documents.
Select the appropriate skill based on the user's request, read the skill document, and follow its workflow.

## Skill Routing

Match the user's request to a skill below, then **read the main document before starting work**.

| Trigger Keywords / Context | Skill | Main Document |
|---------------------------|-------|---------------|
| CV data EDA, image analysis, model evaluation, OOD detection, XAI, calibration, robustness, distribution shift, label quality | cv-analysis-guide | `skills/cv-analysis-guide/cv-analysis-guide.md` |

<!-- Add a row to this table when adding a new skill -->

## Common Rules

1. **Read first:** Always read the skill's main document before starting work.
2. **Interactive workflow:** If the skill has a §0 (or similar setup section), follow it to collect user context first.
3. **Output structure:** Follow each skill's defined output directory structure. Generally `{skill-name}-results/`.
4. **Summary document:** Generate a SUMMARY.md after analysis completion.

## No Matching Skill

If the request doesn't match any skill above, respond normally without consulting a skill.
