# AI Agent Skills Collection

Structured skill documents that AI Agents (Claude Code, etc.) reference when performing domain-specific tasks.

Usable as human-readable references, but designed for AI Agents to read and follow workflows.

## Skills

| Skill | Description | Version |
|-------|-------------|---------|
| [cv-analysis-guide](skills/cv-analysis-guide/) | CV data analysis (EDA), model evaluation, OOD detection, XAI, and more | v1.0.0 |

> See [CATALOG.md](CATALOG.md) for detailed descriptions and trigger conditions.

## Quick Start

### Use a single skill

```bash
# Option A: Copy the skill you need
cp -r skills/cv-analysis-guide/ your-project/docs/skills/

# Option B: Add the entire repo as a submodule
git submodule add https://github.com/<username>/ai-agent-skills.git libs/skills
```

Add a reference in your project's `CLAUDE.md`:

```markdown
## Skills
For CV analysis tasks, read `docs/skills/cv-analysis-guide/cv-analysis-guide.md` and follow §0.
```

### Use the entire repo

Clone and open with Claude Code. The root `CLAUDE.md` auto-loads and routes to all skills.

```bash
git clone https://github.com/<username>/ai-agent-skills.git
cd ai-agent-skills
```

## Repository Structure

```
ai-agent-skills/
├── README.md               # This file
├── CLAUDE.md               # Skill routing hub (auto-loaded by Claude Code)
├── CATALOG.md              # Full skill catalog
├── CONTRIBUTING.md         # How to add new skills
├── CHANGELOG.md
├── LICENSE
├── .gitignore
├── skills/
│   ├── _template/          # Starter template for new skills
│   └── cv-analysis-guide/  # First skill
└── examples/
    └── CLAUDE.md.example   # Multi-skill project integration example
```

## Adding a New Skill

Copy the template and follow [CONTRIBUTING.md](CONTRIBUTING.md):

```bash
cp -r skills/_template skills/my-new-skill
```

## License

MIT — see [LICENSE](LICENSE).
