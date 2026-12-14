# Skill sources and original contributions

The assignment permits writing or reusing skills. This implementation writes nine original, short, task-specific skills in `skills/*/SKILL.md`, informed by the following references. They are conceptual adaptations, not verbatim copies, forks, or imports of upstream code. No third-party skill license is asserted or transferred; upstream materials remain subject to their own licenses.

| Local skill | Reference and adaptation |
|---|---|
| planning | [Emily2040 / data-question-framing](https://github.com/Emily2040/data-science-agent-skills/tree/main/data-science-agent-skills/data-question-framing): explicit framing and decision contract; local fixed Titanic objective and metric. |
| data-profiling, preprocessing, feature-engineering, model-selection | [ericwang915 / data-scientist-skills](https://github.com/ericwang915/data-scientist-skills): lifecycle specialization; original bounded policies for this dataset. |
| exploratory-analysis | [K-Dense-AI / exploratory-data-analysis](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/exploratory-data-analysis/SKILL.md): training-only descriptive inspection and limitations; simplified local chart choices. |
| leakage-audit | [Emily2040 / leakage-adversary](https://github.com/Emily2040/data-science-agent-skills/tree/main/data-science-agent-skills/leakage-adversary): adversarial review and stop verdict; local explicit checks and deterministic enforcement. |
| holdout-evaluation, reporting | Original local contracts for locked evaluation and evidence reporting; informed by general scientific evaluation practices. |
| orchestration | [business-science / ai-data-science-team](https://github.com/business-science/ai-data-science-team): specialized-agent architecture; custom Python implementation with Gemini instead of importing the project. |

Further references: [scikit-learn common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html), [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/), [Data Science Dojo Titanic mirror](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv).

Scientific Agent Skills citation: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065 (as listed in upstream skill).
