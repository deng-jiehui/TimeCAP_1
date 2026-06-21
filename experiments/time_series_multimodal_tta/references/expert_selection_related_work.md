# Expert Selection / Routing Related Work for TTCA

Last updated: 2026-06-16.

This note surveys expert selection papers outside time-series forecasting and maps them to TTCA. The important positioning is: expert selection itself is not new; TTCA should be framed as streaming test-time collaboration between frozen time-series and language experts under distribution shift and LLM-call budget.

## 1. Mixture-of-Experts and Conditional Computation

Core idea: train a gating/router network that activates one or a few experts per input.

- Jacobs et al., "Adaptive Mixtures of Local Experts", Neural Computation 1991.
  - Early gated expert model: multiple local experts plus a gating network.
  - Difference from TTCA: experts and gate are trained jointly/offline; TTCA freezes both experts and adapts only collaboration policy at test time.
  - Link: https://direct.mit.edu/neco/article/3/1/79/5560/Adaptive-Mixtures-of-Local-Experts

- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", ICLR 2017.
  - Modern sparse MoE: trainable gate chooses a sparse combination of neural experts per example.
  - Difference from TTCA: internal model scaling, not routing between independently trained encoder/LLM experts.
  - Link: https://openreview.net/forum?id=B1ckMDqlg

- Fedus et al., "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity", JMLR 2022.
  - Simplifies MoE routing to top-1 expert selection and studies training stability/load.
  - Difference from TTCA: the router is part of model pretraining; no streaming test-time reliability adaptation.
  - Link: https://jmlr.org/papers/v23/21-0998.html

- Zhou et al., "Mixture-of-Experts with Expert Choice Routing", NeurIPS 2022.
  - Experts choose tokens rather than tokens choosing fixed top-k experts; improves load balancing and variable expert assignment.
  - Useful for TTCA framing: routing policy and load/cost constraints matter, not only expert accuracy.
  - Link: https://openreview.net/forum?id=jdJo1HIVinI

## 2. Learning to Defer / Human-AI Deferral

Core idea: a model can either predict or defer to another expert. This is the closest classical literature to TTCA.

- Mozannar and Sontag, "Consistent Estimators for Learning to Defer to an Expert", ICML 2020.
  - Learns a classifier plus rejector/deferral function; casts deferral as cost-sensitive learning.
  - Difference from TTCA: normally supervised offline training with expert labels; TTCA uses source-calibrated reliability and target streaming evaluation.
  - Link: https://proceedings.mlr.press/v119/mozannar20b.html

- Mozannar et al., "Who Should Predict? Exact Algorithms For Learning to Defer to Humans", AISTATS 2023.
  - Studies when classifier or human should predict; shows learning classifier/rejector can be hard and proposes exact/surrogate methods.
  - Useful warning: a simple rejector can be brittle even when an oracle split exists.
  - Link: https://proceedings.mlr.press/v206/mozannar23a.html

- Verma et al., "Learning to Defer to Multiple Experts: Consistent Surrogate Losses, Confidence Calibration, and Conformal Ensembles", AISTATS 2023.
  - Extends deferral to multiple experts and studies calibrated estimates of which expert will be correct.
  - Directly relevant to TTCA's reliability field: estimate expert correctness probabilities, not just confidence.
  - Link: https://proceedings.mlr.press/v206/verma23a.html

- Mao et al., "Two-Stage Learning to Defer with Multiple Experts", NeurIPS 2023.
  - First train a predictor, then learn a deferral function assigning inputs to the most suitable expert.
  - Strong connection to TTCA: frozen predictor/expert first stage, separate second-stage router.
  - Difference from TTCA: not specifically streaming TTA and not LLM-call-budget oriented.
  - Link: https://openreview.net/forum?id=GIlsH0T4b2

## 3. Selective Prediction / Abstention

Core idea: a model predicts only when reliable and abstains otherwise. This is related to sparse LLM calling.

- Geifman and El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS 2017.
  - Given a trained DNN, construct a selective classifier that rejects uncertain inputs to satisfy a risk target.
  - Useful for TTCA: risk-coverage curves and abstention thresholds are accepted evaluation tools.
  - Link: https://papers.neurips.cc/paper/7073-selective-classification-for-deep-neural-networks

- Geifman and El-Yaniv, "SelectiveNet: A Deep Neural Network with an Integrated Reject Option", ICML 2019.
  - Trains prediction and rejection jointly to optimize selective risk under coverage constraints.
  - Difference from TTCA: integrated model training; TTCA cannot retrain encoder/LLM.
  - Link: https://proceedings.mlr.press/v97/geifman19a.html

- Liu et al., "Deep Gamblers: Learning to Abstain with Portfolio Theory", NeurIPS 2019.
  - Adds an abstention option via a loss inspired by portfolio theory.
  - Useful analogy: abstention/calling policy should optimize risk-coverage, not raw confidence alone.
  - Link: https://arxiv.org/abs/1907.00208

## 4. Dynamic Inference / Cascades / Budgeted Prediction

Core idea: spend more compute on harder samples and exit early on easy samples.

- Teerapittayanon et al., "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks", ICPR 2016.
  - Adds early exits and sends difficult samples deeper into the network.
  - TTCA analogy: encoder is cheap early decision; LLM is expensive consultant.
  - Link: https://arxiv.org/abs/1709.01686

- Huang et al., "Multi-Scale Dense Networks for Resource Efficient Image Classification", ICLR 2018.
  - Studies anytime and budgeted batch classification; applies classifiers of varying resource demands at test time.
  - TTCA analogy: budget-aware LLM calls should be evaluated with coverage/cost curves.
  - Link: https://openreview.net/forum?id=Hk2aImxAb

- Wu et al., "BlockDrop: Dynamic Inference Paths in Residual Networks", CVPR 2018.
  - Learns a policy to execute a subset of residual blocks for each input.
  - Difference from TTCA: dynamic path inside one neural network, not cross-expert collaboration.
  - Link: https://openaccess.thecvf.com/content_cvpr_2018/papers/Wu_BlockDrop_Dynamic_Inference_CVPR_2018_paper.pdf

## 5. Online Learning with Expert Advice / Bandits

Core idea: sequentially choose among experts/actions and update trust from feedback.

- Littlestone and Warmuth, "The Weighted Majority Algorithm", Information and Computation 1994.
  - Classical expert-advice algorithm: update expert weights online based on mistakes.
  - TTCA relevance: shared test-time memory can be interpreted as online reliability weighting.
  - Link: https://dl.acm.org/doi/10.1006/inco.1994.1009

- Freund and Schapire, "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting", JCSS 1997.
  - Generalizes online allocation among options; foundation for Hedge/multiplicative weights.
  - Link: https://dl.acm.org/doi/10.1006/jcss.1997.1504

- Auer et al., "The Nonstochastic Multiarmed Bandit Problem", SIAM Journal on Computing 2002.
  - EXP3-style adversarial bandit setting with limited feedback.
  - TTCA relevance: if target labels arrive delayed, collaboration policy can be framed as contextual bandit/partial-feedback routing.
  - Link: https://epubs.siam.org/doi/10.1137/S0097539701398375

- Cesa-Bianchi and Lugosi, "Prediction, Learning, and Games", Cambridge University Press 2006.
  - Standard reference for prediction with expert advice and online decision theory.
  - Link: https://cesa-bianchi.di.unimi.it/predbook/

## 6. LLM Routing / Cascades

Core idea: route each query to a small/large LLM or a cascade to trade off quality and cost. This is close to TTCA's sparse LLM calling, but not time-series TTA.

- Chen et al., "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance", TMLR 2024.
  - Learns LLM cascades to reduce cost and sometimes improve accuracy.
  - Difference from TTCA: routes among LLM APIs, not between time-series encoder and LLM under temporal domain shift.
  - Link: https://openreview.net/forum?id=cSimKw5p6R

- Ding et al., "Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing", ICLR 2024.
  - Routes each query to a small or large model based on predicted difficulty and desired quality.
  - Strong analogy to TTCA call gate.
  - Link: https://openreview.net/forum?id=02f3mUtqnM

- Ong et al., "RouteLLM: Learning to Route LLMs from Preference Data", ICLR 2025.
  - Learns routers that choose between stronger and weaker LLMs using preference data; reports large cost savings without quality loss.
  - Difference from TTCA: no time-series encoder, no source-to-target TTA, no shared memory between heterogeneous experts.
  - Link: https://openreview.net/forum?id=8sSqNntaMr

- Dekoninck et al., "A Unified Approach to Routing and Cascading for LLMs", ICML 2025.
  - Formalizes routing and cascading under quality/cost trade-offs and proposes cascade routing.
  - Useful for TTCA: our budget-aware sparse calling can borrow quality-cost curve reporting.
  - Link: https://proceedings.mlr.press/v267/dekoninck25a.html

## Positioning for TTCA

What prior work already covers:

- Expert/gate architectures are established in MoE.
- Abstention/risk-coverage is established in selective prediction.
- Choosing whether to defer to another expert is established in learning-to-defer.
- Cost-aware routing is established in dynamic inference and LLM routing.

What TTCA can still claim:

- The target is not model parameters, prompts, or prototypes, but a test-time collaboration policy between frozen heterogeneous experts.
- The experts are heterogeneous: a cheap time-series encoder and an expensive LLM consultant.
- The setting is streaming test-time adaptation under time-series domain shift.
- The policy must decide both whether to call the LLM and whether to adopt its prediction after seeing conflict/agreement evidence.
- The memory is shared: encoder logits, LLM labels/evidence, agreement/conflict state, and router decisions can update reliability estimates over the target stream.

Recommended writing angle:

> TTCA is closest to learning-to-defer and LLM routing, but differs by studying streaming test-time collaboration between frozen time-series and language experts under temporal distribution shift. Unlike MoE, the experts are not jointly trained; unlike selective prediction, rejection is not the endpoint but triggers an expensive language expert; unlike LLM routing, the routing problem is cross-modal and target-shifted.

## TTCA Experiment Ideas Inspired by the Literature

### 1. Risk-Coverage / Selective Prediction Curves

Inspired by selective classification and abstention papers.

- Treat "call LLM" as the reject option.
- Sweep uncertainty thresholds on the source-calibrated stream.
- Report macro-F1, accuracy, call rate, harmful switches, and risk-coverage AUC.
- Key question: does TTCA really dominate best-single at the same coverage?

### 2. Learning-to-Defer Router

Inspired by Mozannar/Sontag, Verma et al., and two-stage deferral.

- Train a source-only router that predicts whether encoder or LLM is more likely correct.
- Use features such as encoder entropy, margin, LLM agreement, retrieval purity, and task type.
- Compare:
  - confidence thresholding,
  - logistic regression router,
  - small MLP router,
  - calibrated probability + utility threshold.
- Key question: how much of the oracle gap can a learned deferral policy capture without target labels?

### 3. Multi-Expert Correctness Calibration

Inspired by multi-expert deferral and conformal ensemble work.

- Predict `P(encoder correct)` and `P(LLM correct)` separately.
- Choose the expert with higher expected utility, not just higher confidence.
- Add calibration methods:
  - temperature scaling,
  - isotonic regression,
  - bucketed reliability table,
  - conformal prediction for abstain/defer.
- Key question: is the bottleneck confidence miscalibration or missing state?

### 4. Budgeted Cascade / Early-Exit Policy

Inspired by BranchyNet, MSDNet, and LLM cascades.

- Build a two-stage cascade:
  - stage 1: encoder-only prediction,
  - stage 2: call LLM only when stage 1 is uncertain or conflicting.
- Compare fixed budget points and full curves.
- Add a "do not over-call" guard on selected label drift or JS divergence.
- Key question: can a simple cascade beat the current sparse-call gate on both F1 and cost?

### 5. Online Expert Advice / Bandit Update

Inspired by Weighted Majority and EXP3.

- Simulate a streaming router that updates expert trust after each labeled sample.
- Maintain weights for encoder vs LLM and update them online from realized correctness.
- Compare against static thresholds and source-only router.
- Key question: does sequential trust adaptation fix the weather_sf-style drift failure?

### 6. Oracle-Gap Decomposition

Inspired by all of the above, but especially deferral and routing.

- Decompose oracle gap into:
  - missed correct LLM calls,
  - harmful LLM switches,
  - missed encoder retention,
  - wrong abstentions.
- Report this per dataset and per budget.
- Key question: is the remaining gap mostly call-gate recall, adoption precision, or target drift?

### Practical Priority for TTCA

1. Risk-coverage curves with the current streaming source-threshold policy.
2. Learned source-only deferral router.
3. Online update / bandit-style trust weighting.
4. Drift guard for the failure case (`weather_sf`).
5. If needed, richer multi-expert calibration and conformal deferral.
