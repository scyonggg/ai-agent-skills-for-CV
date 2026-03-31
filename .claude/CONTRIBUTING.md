# Contributing — Adding New Skills

## Steps

### 1. Copy the Template

```bash
cp -r skills/_template skills/<your-skill-name>
```

Use `kebab-case` for skill names (e.g., `nlp-evaluation-guide`, `mlops-pipeline-checklist`).

### 2. Skill Directory Structure

```
skills/<your-skill-name>/
├── README.md                   # Human-readable intro
├── <your-skill-name>.md        # Main skill document (the core file AI Agents read)
├── docs/                       # Supporting documents (optional)
└── examples/                   # Usage examples (optional)
```

### 3. Main Document Structure

```markdown
---
name: <skill-name>
description: >
  One-paragraph description. Include trigger keywords generously since
  AI Agents select skills based on this description.
---

# Skill Title

## 0. Interactive Workflow (recommended)
Context collection → method filtering → output directory rules.

## 1–N. Content Sections
Actual methodology / procedures / knowledge.

## Appendix (optional)
Tools, libraries, etc.
```

**Key principles:**
- Include a **§0 Interactive Workflow** so the Agent identifies user context before acting.
- Output directory convention: `{skill-name}-results/` with `01_method/`, `02_method/` subdirectories.
- Include `SUMMARY.md` generation rules.
- Aim for under 500 lines. If longer, split into supporting documents in `docs/`.

### 4. Register the Skill

Update these three files:

**(a) `CLAUDE.md`** — Add a row to the routing table.

**(b) `CATALOG.md`** — Add a skill entry in the same format as existing ones.

**(c) `README.md`** — Add a row to the skills table.

### 5. PR Checklist

- [ ] `skills/<name>/` directory created
- [ ] Main skill document written
- [ ] `skills/<name>/README.md` written
- [ ] `CLAUDE.md` routing table updated
- [ ] `CATALOG.md` entry added
- [ ] `README.md` skills table updated
- [ ] `CHANGELOG.md` entry added

## Modifying Existing Skills

Edit files within the skill's directory only. Bump the version and add a CHANGELOG entry.

## Conventions

- Skill names: `kebab-case`
- Main document filename: matches directory name (e.g., `cv-analysis-guide.md`)
- Output directory: `{skill-name}-results/`
- Subdirectories: `01_`, `02_` ... numeric prefix + `snake_case`
- Language: English preferred; consistency within a skill is required
