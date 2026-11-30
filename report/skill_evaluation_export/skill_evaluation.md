# Agent Evaluation, Skill Evaluation, and Budgeted Success Rate

*Conversation export — user questions and assistant responses. Visuals are reproduced as static PNGs; interactive sliders are omitted. Equations use Markdown LaTeX notation.*

## User

uh shouldnt function sequence and parameters be require dfor agent eval? if it invents some other route although its defined in the skill, isnt this the agents fault

## Assistant

Yes. I was conflating **agent outcome evaluation** with **agent instruction-following evaluation**.

For your framework, I think the distinction should be based on **which component is being evaluated and which component is treated as ground truth**.

### 1. Agent evaluation vs. skill evaluation

![Agent evaluation vs. skill evaluation](assets/agent_vs_skill.png)

When evaluating the agent, the skill is the specification. When evaluating the skill, the skill itself is a variable that can be improved.

### 2. Example

Suppose the handwritten skill explicitly requires:

```python
data = fetch_portfolio(desk="GSP-IG-CA")
filtered = filter_portfolio(data)
result = calculate_stress(filtered, shock=25)
```

The agent instead invents another route:

```python
result = calculate_stress_from_csv(shock=25)
```

Both produce the correct answer.

**Agent evaluation:** Fail. The agent did not follow the explicitly prescribed instructions.

**Skill evaluation:** Potentially pass. The alternative execution is acceptable provided it satisfies all independent business requirements.

Now suppose the skill optimizer discovers that `calculate_stress_from_csv()` is more efficient and rewrites the skill to explicitly recommend it.

The new execution would pass both evaluations, because the agent is now correctly following the evolved skill.

### 3. Which checks should be required?

For your state-transition framework, I would define the following:

| Check | Agent evaluation | Skill improvement evaluation |
|---|:---:|:---:|
| Skill selection | Required | Required |
| Proceed / clarify / reject | Required | Required |
| Subflow selection | Required | Diagnostic* |
| Function sequence | Required | Diagnostic* |
| Function parameters | Required | Diagnostic* |
| Intended outcome | Required | Required |

*Unless the check represents an independent business requirement, in which case it remains required.*

For agent evaluation, function sequence and parameters should be checked against what the skill actually mandates, rather than enforcing an arbitrary reference trajectory where the skill allows flexibility.

### 4. Why this distinction matters for your research

Consider a skill that explicitly instructs the agent to pass `shock=50` when the correct business requirement is `shock=25`.

| Agent behavior | Agent adherence | Skill effectiveness |
|---|:---:|:---:|
| Follows skill and uses 50 | Pass | Fail |
| Ignores skill and uses 25 | Fail | Pass |
| Skill is repaired; agent follows it and uses 25 | Pass | Pass |

This illustrates why you cannot use the same ground truth for both evaluations.

I would formally distinguish:

- **Agent evaluation:** Correctness of execution relative to the supplied instructions.
- **Skill evaluation:** Correctness of induced behavior relative to independently defined task requirements.

Your state-transition framework can support both by changing the applicable checks and their reference expectations.

**Agent evaluation measures whether the agent can follow a procedure. Skill evaluation measures whether that procedure is worth following.**

---

## User

but i feel other things matter. like cost variance across seeds (poorly defined skill may sometimes take 20 turns, sometimes 2 turns, vs a good skill will be more consistent?), tool call variance etc etc. although two skills get the correct output, the quality can largely differ. how can i represen tthiss

## Assistant

Yes. You're identifying the difference between **skill correctness and skill quality**. Binary pass/fail only captures one dimension of a skill's quality.

A well-written skill should reduce the uncertainty involved in task execution. It should not only help the agent arrive at the correct outcome, but help it do so reliably, efficiently and predictably.

I would represent skill quality as a **multi-dimensional evaluation objective**, rather than a single pass rate.

### 1. Dimensions of skill quality

| Dimension | What it measures | Potential metrics |
|---|---|---|
| Discoverability | Does the agent know when to use the skill? | Selection precision, recall, false triggers |
| Correctness | Does it achieve the intended outcome? | Task pass rate |
| Reliability | Does it succeed consistently across runs? | Per-case success probability, consistently passing cases |
| Efficiency | How much work is required? | Tokens, latency, turns, tool calls |
| Predictability | How variable is execution across runs? | Cost variance, turn variance, tail latency |
| Generalizability | Does it work beyond the cases it was optimized on? | Held-out pass rate |
| Conciseness | How much context does the skill itself consume? | Skill token count |
| Robustness | Does it tolerate changes in inputs and conditions? | Pass rate under perturbations |

All of these can improve or deteriorate independently during skill evolution.

### 2. Example: three skills with identical pass rates

Suppose you execute the same test case five times with different seeds, holding the executor and environment fixed.

![Number of agent turns per seed. All executions produce the correct outcome.](assets/turns_across_seeds.png)

| Metric | Skill A | Skill B | Skill C |
|---|---:|---:|---:|
| Pass rate | 100% | 100% | 100% |
| Mean turns | **3.4** | 5.6 | 12.4 |
| Median turns | 3 | **2** | 12 |
| Std. deviation (population) | **0.49** | 7.20 | **0.49** |
| Worst-case turns observed | **4** | 20 | 13 |

Skill A is arguably the best overall. However, binary evaluation treats all three skills as equally good.

Skill B is particularly interesting. It might have ambiguous instructions that occasionally send the agent into an unnecessary exploration or recovery loop. Skill C might have overly prescriptive instructions requiring redundant steps every time.

These suggest different opportunities for skill improvement, even though neither skill produces an incorrect answer.

### 3. What about tool call variance?

I would distinguish three types of execution variability.

![Cost variability, trajectory variability, and outcome variability](assets/execution_variability.png)

I would penalize unnecessary cost variability and outcome variability, but **not necessarily trajectory variability**.

There may be multiple equally valid and efficient ways to solve a task. A good skill might intentionally give the agent flexibility. You don't want to confuse determinism with quality.

For trajectory analysis, you could measure sequence edit distance, redundant tool calls, retry frequency and the number of unique execution paths. These are useful diagnostics, but not necessarily optimization objectives.

### 4. How to formally represent skill quality

For a fixed executor $A$, skill $S$, test cases $T$, and repeated runs, you could define a quality vector:

$$
Q(S\mid A,T)=
\begin{bmatrix}
\text{Selection accuracy}\\
\text{Task success rate}\\
\text{Mean execution cost}\\
\text{Within-case cost variability}\\
\text{Tail execution cost}\\
\text{Skill token count}
\end{bmatrix}
$$

The first two dimensions are maximized; the remaining four are minimized.

Importantly, calculate variance **within each test case across seeds**, before aggregating across test cases.

$$
V_{\text{cost}}(S)=
\frac{1}{|T|}\sum_{t\in T}
\operatorname{Var}_{s}[C(t,s)]
$$

Otherwise, you would conflate variability caused by differences in task difficulty with variability caused by inconsistent execution.

For your existing three-seed evaluation setup, variance can serve as an exploratory metric, but three observations per case are insufficient for confidently estimating tail behavior. More repetitions on a representative subset would strengthen that analysis.

### 5. A metric I particularly like: budgeted success rate

Instead of treating cost and correctness as completely separate, you could measure the probability that the agent succeeds **within a given computational budget**.

$$
P_{\text{success}}(b)=
P(\text{Pass}\land \text{Cost}\leq b)
$$

![Success rate under different execution budgets, using the same three illustrative skills](assets/budgeted_success_three_skills.png)

All three skills eventually reach 100% correctness, but their performance under resource constraints differs significantly.

This is particularly relevant in production, where you care not only whether an agent eventually succeeds, but whether it succeeds within an acceptable cost and latency.

### 6. How I would incorporate this into your skill evolution framework

I would separate evaluation into three levels:

![Three levels of skill evaluation: functional correctness, execution quality, and statistical skill quality](assets/evaluation_levels.png)

This also means that your skill optimizer should potentially receive **successful but inefficient trajectories**, not just failed trajectories.

For example:

| Observation | Potential improvement |
|---|---|
| Incorrect skill selected | Refine frontmatter |
| Incorrect outcome | Repair instructions |
| Correct outcome but excessive tool calls | Simplify workflow |
| Correct outcome but high variance across seeds | Disambiguate instructions |
| Consistently correct but expensive | Remove redundant steps |
| Good training performance but poor held-out performance | Generalize instructions |

### 7. Should you combine everything into a reward function?

You could, but I would avoid doing so initially. Arbitrary weights introduce an additional research variable and can allow efficiency gains to compensate for correctness regressions.

Instead, I would use **constrained multi-objective optimization**:

- **Primary objective:** Maximize functional success rate.
- **Constraints:** Preserve mandatory business requirements and limit regressions.
- **Secondary objectives:** Minimize execution cost, cost variability and skill size.

You can then compare skill versions using Pareto dominance rather than arbitrarily declaring that saving 1,000 tokens is worth a 2% reduction in correctness.

For your current research, I would retain binary pass/fail as the primary measure of repair effectiveness and report execution quality separately. This keeps your comparison against methods such as Trace2Skill interpretable while enabling a more comprehensive assessment of the evolved skills.

Ultimately, I think a useful working definition for your project is:

> **A high-quality skill is a compact set of instructions that reliably elicits the intended behavior from a fixed executor, across a distribution of tasks, with minimal and predictable computational expenditure.**

This definition captures considerably more than either skill adherence or task success alone.

---

## User

can u explain **budgeted success rate?** is the diagram you showed still refering to the same example you gave in step 2? just show me a simple example and ill undrstand

## Assistant

Yes, the diagram refers to exactly the same example from step 2.

**Budgeted success rate is the percentage of executions that produce the correct outcome within a specified computational budget.**

Suppose we run the same task five times with two different skills. All executions eventually succeed.

| Run | Skill A (turns) | Skill B (turns) |
|---|---:|---:|
| Seed 1 | 3 | 2 |
| Seed 2 | 4 | 2 |
| Seed 3 | 3 | 2 |
| Seed 4 | 4 | 2 |
| Seed 5 | 3 | 20 |
| **Regular success rate** | **100%** | **100%** |

Now suppose we impose a budget of **4 turns**.

![Budgeted success rate at a four-turn budget: Skill A 100%, Skill B 80%](assets/four_turn_budget.png)

Skill B's fifth execution is considered unsuccessful **under this budget**, even though it eventually produces the correct answer.

### What happens as we increase the budget?

![Budgeted success rate as a function of turn budget for skills A and B](assets/budgeted_success_two_skills.png)

The graph reveals something that regular pass rate cannot:

- **Skill B** is usually faster but occasionally extremely expensive.
- **Skill A** is more predictable and reliably succeeds within four turns.
- Both achieve 100% success eventually.

You can also replace turns with tokens, tool calls, latency or dollar cost.

**The benefit of budgeted success rate is that it captures correctness, efficiency and execution predictability together, without requiring you to assign arbitrary weights to each metric.**

---

## User

but doesnt this require running many seeds

## Assistant

Yes, but **you don't necessarily need many seeds per test case to measure aggregate budgeted success rate**. You need many seeds if you want to accurately characterize the variability of an individual test case.

Suppose you have 20 test cases with 3 seeds each, giving you 60 executions per skill.

| Metric | Skill A | Skill B |
|---|---:|---:|
| Successful executions | 54/60 | 54/60 |
| Successful within 5 turns | 50/60 | 38/60 |
| Successful within 10 turns | 53/60 | 45/60 |
| Regular success rate | 90% | 90% |
| Budgeted success rate (5 turns) | **83.3%** | **63.3%** |
| Budgeted success rate (10 turns) | **88.3%** | **75%** |

You already have a useful signal that Skill A is more computationally efficient across your task distribution.

However, different metrics have different sampling requirements:

| Metric | Is 3 seeds per case reasonable? |
|---|---|
| Aggregate pass rate | Yes, as an initial estimate |
| Aggregate mean cost | Yes |
| Aggregate budgeted success rate | Yes |
| Per-case cost variance | Weak estimate |
| Per-case execution reliability | Weak estimate |
| Rare expensive executions | No |
| P95/P99 execution cost | Generally insufficient |

### What I would do for your experiment

Given your computational budget, I would keep your existing three-seed setup and report:

- **Pass rate:** Functional correctness.
- **Mean execution cost:** Efficiency.
- **Budgeted success rate curve:** Correctness under resource constraints.
- **Mean within-case cost variance:** Exploratory measure of execution consistency.

Use a paired, task-level cluster bootstrap for confidence intervals, since executions of the same test case are not necessarily independent.

The particularly nice thing about budgeted success rate is that **it requires zero additional agent executions**. You simply reuse the correctness and cost measurements you're already collecting and evaluate them at different budget thresholds.

I would only increase the number of seeds if execution variability itself becomes a primary research question rather than a secondary evaluation metric.

---

## User

in step 4, u say represent it as a vector. whats the point of this vector. how exactly do we optimize for it, do u mean this in the context of RL?

## Assistant

No, I don't necessarily mean this in the context of RL. The vector is primarily a way to **represent skill quality without prematurely collapsing multiple dimensions into a single scalar score.**

There is a distinction between representing quality and optimizing quality.

### 1. What's the point of the vector?

Suppose you have an original skill and three evolved versions.

$$
Q(S)=[\text{Accuracy},\text{Cost},\text{Cost Std},\text{Size}]
$$

You evaluate all four skills using the same executor, test cases and experimental conditions.

| Metric | Original | Skill A | Skill B | Skill C |
|---|---:|---:|---:|---:|
| Pass rate ↑ | 80% | 90% | 80% | 90% |
| Mean turns ↓ | 10 | 8 | 4 | 12 |
| Turn std. dev. ↓ | 4 | 2 | 1 | 5 |
| Skill tokens ↓ | 2,000 | 1,800 | 1,500 | 2,500 |

Each column represents a quality vector.

If you only measured pass rate, Skills A and C would be considered equally good, even though A is clearly preferable.

The vector preserves that information. However, **the vector itself does not tell you which skill to choose when metrics conflict.** You need a decision rule for that.

### 2. How do we optimize for it?

There are three possible approaches.

#### Approach A — Weighted scalar reward

Combine everything into a single score:

$$
R(S)=w_1P(S)-w_2C(S)-w_3V(S)-w_4L(S)
$$

Where:

- $P$: Pass rate
- $C$: Mean execution cost
- $V$: Cost variability
- $L$: Skill length

This is similar in spirit to what SkillOS does with its composite reward. You could use this for RL, but you could equally use it to rank candidate skills generated by an LLM.

The problem is deciding the weights and normalizing metrics with different scales. How many tokens saved is worth a 1% reduction in correctness?

#### Approach B — Pareto optimization

Instead of combining the metrics, consider them independently.

A skill is **Pareto dominated** if another skill is at least as good in every dimension and strictly better in at least one.

![Pareto optimization chart: Skill A and Skill B are nondominated; Original and Skill C are dominated.](assets/pareto-optimization.png)

*Two-dimensional projection of the quality vector.*

Skill A dominates Skill C because it is equally correct but more efficient, more predictable and smaller.

However, neither A nor B dominates the other:

- A is more accurate.
- B is more efficient.

Both are valid candidates. Pareto optimization preserves these trade-offs rather than imposing arbitrary weights.

#### Approach C — Constrained or hierarchical optimization

This is what I would recommend for your risk analysis agent.

Treat correctness as the primary objective and optimize efficiency subject to preserving correctness.

For example:

$$
\min_S \quad \mathbb{E}[C(S)]
$$

Subject to:

$$
P(S)\geq P(S_{\text{original}})
$$

And no violations of mandatory business constraints.

Alternatively, prioritize objectives hierarchically:

![Hierarchical optimization: prioritize correctness, efficiency, predictability, and conciseness in that order.](assets/hierarchical-optimization.png)

Under this approach, you would select Skill A.

### 3. How does this work without RL?

Consider your Trace2Skill-based skill improvement pipeline. You could incorporate the vector into a propose–evaluate–select loop.

![Skill improvement pipeline: original skill, LLM skill optimizer, three candidates, evaluation framework, selection rule, and promotion.](assets/skill-optimization-pipeline.png)

No gradient updates, policy training or reinforcement learning are required. You are optimizing the **skill text**, not the model weights.

This is effectively a form of black-box optimization over natural-language instructions.

### 4. Do you actually need to optimize all these metrics for your research?

I would distinguish three things:

| Concept | Purpose |
|---|---|
| Optimization objective | What the skill optimizer is trying to improve |
| Optimization feedback | Information supplied to the optimizer to guide repairs |
| Evaluation metrics | How you measure the resulting skill's quality |

**They do not have to be identical.**

For your current research, I would probably use:

| Category | Your experiment |
|---|---|
| Optimization objective | Maximize functional pass rate |
| Optimization feedback | Structured state-transition verification results |
| Primary evaluation metric | Held-out pass rate |
| Secondary evaluation metrics | Skill selection accuracy, execution cost, within-case cost variance, tool calls, skill length |
| Constraints | Regression prevention and business requirements |

This means you don't even need to modify Trace2Skill's optimization objective to investigate these additional dimensions. You can simply measure whether your proposed method produces skills that are not only more correct, but also more efficient and predictable.

With your three-seed setup, I would treat cost variance as a secondary exploratory metric because its estimate will be noisy.

That could actually lead to an interesting finding: two skill improvement methods might achieve identical pass rates, but the method receiving structured evaluation feedback could produce more precise instructions that reduce unnecessary agent exploration.

**The quality vector is a representation of everything you care about. The objective function is a decision about which of those things you actively optimize.** For your current experiment, I would keep the former comprehensive and the latter simple.
