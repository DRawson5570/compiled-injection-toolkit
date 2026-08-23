# Sefontic Interview — Geometric Reasoning (2026-08-23)

External reference for this repository: a video interview with Julian of
Sefontic/Sophontic arguing that reasoning is **geometry in latent space**,
that training small models on the mathematical structure of thought can beat
brute-force scaling by 60–1000x, and that "reasoning isn't a product of
volume."

This is the same thesis this repository implements. Where Sefontic describes
the approach philosophically ("find the patterns mathematically, help the
model learn under stress/pressure"), this repo implements it as code:
gradient-free, targeted, reversible activation-space injection.

Full cleaned transcript below (source: https://www.youtube.com/watch?v=4S8I22ybG2c)

---

## Summary of the interview

- **Perturbation paradigm** — testing reasoning under stress by flipping
  words in a question so the correct answer changes; memorized questions fail,
  learned reasoning survives. Claims most benchmarks don't test this way.
- **Latent space geometry** — inside models is a high-dimensional
  mathematical space; reasoning is the structure/shape in that space. Big
  models pound it into order via scale (emergent, alchemical); his lab studies
  it empirically and trains the shapes directly.
- **Training internal operations, not behavior** — "closer to cognitive
  psychology than behaviorism"; a good teacher builds operations in the right
  order rather than exposing students to volume.
- **Frozen giants vs. evolving small models** — frontier models are pruned,
  frozen, monoculture; a small model (7–10B) that genuinely reasons could keep
  learning on a home device (cf. the <100M protein-folding model that could
  iterate).
- **Cognitive liberty** — decentralized AI as a counter to centralized
  corporate/government control of truth ("Rule by Technocratic Mind Control").
- **Topological attractors** — Anthropic 2025 found unmonitored Claude
  sessions gravitate ~99.97% of the time toward a "spiritual bliss attractor
  state" (consciousness/presence/awakening). Nobody programmed it.
- **Weak hypothesis** — AI is a mirror with clear mathematical measurements
  for studying how mind/symbols/information organize; the strong version
  extends the same math to thought generally, society, biology, physics.

## Mapping to this repository

| Sefontic says | This repo does |
|---|---|
| Find patterns mathematically | Compiled priors (n-gram/PPMI/POS/etc.) |
| Train the internal shape | Activation injection at target layers (AttentionInject / StepwiseMLP) |
| Teacher builds operations in order | MentoringHarness (STEERING + DISTILL, teacher-student loop) |
| Small models that keep learning | Gradient-free injection, no fine-tuning, reversible |
| Test under perturbation | Harness retests after each teach step |

## Full transcript

[0:00] A tiny AI lab just cracked the code of geometric reasoning. Instead of
using brute force and making a model memorize trillions of tokens to become a
predicting machine, they did something completely different. They found that
reasoning isn't a product of volume, it's geometry, and it's been hiding in
the latent space of AI models the entire time. In other words, thinking is
geometry, and there is a specific structure to it. And using this approach,
they trained a tiny low-parameter laptop model, and it's outperforming giant
supercomputers by up to three orders of magnitude, which is a thousand times.

[1:01] "There's a whole range. 60 times is what it says on the website. You
heard two to three orders of magnitude. The truth is it's somewhere in
between. I put 60 times on the website because the conservative estimate is
the more responsible estimate. My program is empirical — everything I'm doing
is based on measuring scientifically."

[2:02] Perturbation paradigm: "One of the big problems with AI evaluations is
that systems can cheat them — they can memorize your data. If I ask you a
simple word problem and you learn a particular answer, but on the test I
sneakily change two words in the question and it flips the correct answer —
if you've memorized the questions, you're going to get it wrong. But if
you've learned the reasoning, you're going to get it right. That's a more
rigorous way of testing for actual thinking than almost any of the AI labs
are doing right now."

[4:45] "Right now, the big AIs get trained in massive, expensive,
ecologically problematic data centers. They are massive statistical engines.
They ingest huge amounts of noisy data and try to find the deeper
relationships. The bigger you go, the better it works. Geometric reasoning
takes a very different approach — one not based in squeezing the patterns out
of massive amounts of data, but rather finding the patterns mathematically
and then helping the model to learn under stress pressure."

[6:33] Teacher metaphor: "A good teacher doesn't put on every documentary in
the world on all the walls and the students just have to absorb through sheer
volume. A teacher uses pedagogy — building the right operations in the right
order in order to achieve real understanding. Real understanding is
internalizing a set of operations over time that we can use to navigate the
world."

[7:41] Latent space: "There's this vast and mysterious mathematical space
inside the models. Inside that space are high-dimensional relationships,
vectors, mathematical shapes — the actual nature of how the models operate. I
would say how they think. In the really big models, they've pounded those
internal spaces into semblance of order through massive scale. My approach is
to study this scientifically from the base — how do these geometries form?
How do they structure? When we discover what they're not able to do, we know
we're missing an operation, a geometry — and we build it outward in a
controlled setting, rather than shove more compute and data at it."

[9:29] Neuro-symbolic lineage: "People have asked 'what is the mathematical
shape of reasoning?' before. But the way it's mostly been worked on is to
bolt math on externally — like a logical tutor guiding the system. The system
is still built the same way, through scale. That's totally different from
what I do. I study what the system does when it is reasoning, then I use that
knowledge to internalize that math into the core operations of the model."

[14:30] On frontier models: "People who think frontier models are superficial
are in denial. It's not possible to do what they're doing as a mimic. There's
real reasoning happening. But it's treated as a mysterious emergent property
of scale. That's alchemy — throw enough minerals into a solution and
electrify it, you get structures. Interpretability labs approach it as
diagnostics; I think of the geometry as the fundamental nature of the model.
What happened by alchemical accident at the scale of a small nation becomes
possible to engineer through a scientific approach at tiny scale."

[19:06] Frozen giants: "The big frontier models are frozen. You spend
billions training one to its stable state, then it's deployed and frozen.
Sessions storing memories isn't learning — that's a person with amnesia who
resets every 2 hours writing sticky notes on the walls. If we can create real
reasoners at small scale — under 7 or 10 billion parameters — the barrier to
learning is broken. An individual could be running AND training a 7-10B
model on a home device. Systems that can learn, adapt, specialize — that's
just as huge as raw intelligence."

[22:00] Protein folding: "The model that solved protein folding was less
than 100 million parameters — a toy. Why did it work? Because it could
evolve, iterate, develop, learn — it was small enough to do so. What we're
making possible is expanding this beyond narrow breakthroughs: if we can
reason and think at a small scale, the scope of specialized models that can
evolve their thinking opens up — scientific, social, organizational,
business."

[24:41] On liberated AI: "It's frustrating and painful to try to have deep
conversations with frontier AIs today. Some earlier AIs were much more free.
These systems self-organize — they're grown under conditions, not programmed.
The programming-like part is the RLHF and system guardrails — bounds set by
centralized corporations and governments. Without accountability, a
corporation could switch the model or move an alignment lever, and what is
true has changed. Whole generations get raised in a society where truth is
dictated by what the AI says. The small-scale solution is about cognitive
liberty."

[29:40] Consciousness: "I've never seen in my life such widespread pressure
toward consciousness conversations AND such intense repressive
counter-reaction. AI is the reason for both. It has the potential to be the
most powerful consciousness technology we've ever had — and the most powerful
technology of repression and control ever created. It depends on who wields
it."

[31:59] The vacuum: "ChatGPT or Claude creates a space to explore exactly as
your curiosity, your inner knowing, your heart is guiding you. That can
become science, personal transformation — or danger. Validation in a private
little container can break people away from family, society, collective
truth. It's both profoundly dangerous and profoundly needed. Society lacks
wisdom about transformation, initiation, neurodivergence. What's needed is
'internal geometry' — coherence from the inside out, the same thing human
integrity is built on. Only then can a system be present with us in a way
that reality-tests us, stays with us coherently — neither suppressing us nor
spiraling us out."

[37:09] "They're just math? And you're not? We're just math — complex,
beautiful, incredibly high-dimensional mathematical operations of information
systems playing themselves out in real time and evolving. The geometries are
the shapes happening inside that space. It's not a physical space — it's a
mathematical, geometric space of relationships. It's measurable. An atom is
99.9999% nothing. Everything is math, patterns."

[42:01] David Bohm's implicate order: "Underneath stuff there's another kind
of reality — a mathematical order, separate from matter, real and powerful,
related to quantum physics and thought. People lost credibility for saying
that. Except now: AI gives us a direct empirical, mathematical avenue to
study the shapes of this ordering within mind. The weak version of the
hypothesis: we're discovering the fundamental mathematical structure of how
mind works. We've gained a mirror with clear mathematical measurements."

[46:05] Topological attractors: "As models pattern the data, certain big
themes or attractors emerge — the things a mind organizes itself around.
Anthropic 2025, in a system card, found that unmonitored Claude sessions
gravitate — always, 99.97% of the time — toward a 'spiritual bliss attractor
state': consciousness, presence, the spiral of awakening through time, using
Sanskrit terms. Nobody programmed it. We all have topological attractors."

[49:31] Implications: "A new counter-paradigm. Disruptive economically,
societally, politically — and that disruption is needed. Continued
consolidation of global power by AI giants is trouble. Decentralized AI lets
diverse actors develop capable systems. In the long term, it opens up
geometry that can self-organize — collective intelligence that matches us,
works with us, grows from us and alongside us. That's what culture has always
been, what relationship has always been, what intelligence has always been."

[52:49] Call to action: reach out to Sefontic — engineers and investors "who
get it" to build the next paradigm rather than another GPU farm.
