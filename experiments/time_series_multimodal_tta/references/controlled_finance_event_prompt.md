# Controlled Finance Event Prompt

This prompt is **finance-only** and is for future online generation of finance
event/context records. It is not used by the current fixed TimeCAP finance
experiments. Do not reuse this vocabulary for weather, healthcare, or other
domains: those domains need their own controlled schemas and object-aware
direction rules. The transferable idea is only the protocol: make
LLM-generated text machine-readable by forcing all state/forward signals into
closed-vocabulary JSON fields. Downstream code should parse only the enum
fields, never free-form `rationale`.

## Design Rules

- Return exactly one JSON object.
- Do not output markdown, prose outside JSON, or extra keys.
- Use only the provided 20-market-day summary and optional pre-prediction news.
- Do not use ground-truth labels, future returns, or information after the
  prediction date.
- Describe the past/current market state separately from forward-looking cues.
- If evidence is descriptive only, set `forward_direction` to `unknown`.
- If the text is ambiguous, prefer `mixed` or `unknown` over forced `up/down`.
- Use only the enum values listed in this document.
- Natural language is allowed only in `rationale`, and downstream feature code
  must ignore it.
- This schema must not be applied to non-finance datasets. For another domain,
  define a separate vocabulary and separate direction/polarity rules first.

## Closed Vocabulary

`asset`

- `sp500`
- `nikkei`
- `vix`
- `ftse`
- `gold`
- `oil`
- `eur_usd`
- `usd_jpy`
- `usd_cny`
- `global_equity`
- `macro`
- `unknown`

`event_type`

- `target_index_state`
- `volatility_state`
- `global_equity_state`
- `safe_haven_state`
- `energy_state`
- `fx_state`
- `macro_policy_state`
- `forward_outlook`
- `unknown`

`state_direction`

- `up`
- `down`
- `stable`
- `mixed`
- `unknown`

`forward_direction`

- `up`
- `down`
- `stable`
- `mixed`
- `unknown`

`horizon`

- `past_window`
- `next_day`
- `short_term`
- `unknown`

`evidence_role`

- `descriptive_state`
- `forward_looking`
- `risk_regime`
- `cross_asset_context`
- `unknown`

`confidence`

- `low`
- `medium`
- `high`

`polarity_for_target`

- `support_up`
- `support_down`
- `support_stable`
- `mixed`
- `unknown`

`allowed_state_phrases`

- `target_up`
- `target_down`
- `target_stable`
- `target_mixed`
- `volatility_up`
- `volatility_down`
- `volatility_stable`
- `risk_on`
- `risk_off`
- `safe_haven_up`
- `safe_haven_down`
- `oil_demand_up`
- `oil_demand_down`
- `oil_supply_shock`
- `fx_stress_up`
- `fx_stress_down`
- `macro_growth_up`
- `macro_growth_down`
- `policy_tightening`
- `policy_easing`
- `unknown`

## Object-Aware Direction Rules

Use these rules to avoid treating all words such as `higher` or `decreased`
the same way.

- Target index up -> `polarity_for_target=support_up`.
- Target index down -> `polarity_for_target=support_down`.
- Target index mixed/volatile without net direction ->
  `polarity_for_target=mixed`.
- VIX or volatility down -> `polarity_for_target=support_up`.
- VIX or volatility up -> `polarity_for_target=support_down`.
- Gold/safe-haven demand up -> `polarity_for_target=support_down` unless the
  text explicitly says risk appetite improved.
- Gold/safe-haven demand down -> `polarity_for_target=support_up`.
- Oil up because demand improved -> `polarity_for_target=support_up`.
- Oil up because supply shock/inflation pressure -> `polarity_for_target=support_down`.
- Oil down because demand weakened -> `polarity_for_target=support_down`.
- Oil down because supply normalized -> `polarity_for_target=support_up`.
- FX stress up -> `polarity_for_target=support_down`.
- FX stress down -> `polarity_for_target=support_up`.
- Purely descriptive past-window evidence should set `forward_direction=unknown`
  unless the text explicitly includes outlook/expectation language.

## Prompt Template

System:

```text
You are a controlled financial event normalizer for a machine parser.
Return exactly one JSON object and no other text.
You must use only the allowed enum values from the user prompt.
Do not invent labels, event types, direction words, or extra keys.
Free-form text is allowed only inside rationale fields.
```

User:

```text
Task: Convert the provided 20-market-day finance summary into controlled event
context records for next-day market-direction modeling.

Important:
- This is NOT a request to predict the next-day label.
- Separate descriptive past/current state from forward-looking cues.
- If the summary only describes the past/current state, set forward_direction
  to unknown.
- Use object-aware rules: for example, VIX down supports target up; target index
  down supports target down; safe-haven gold up often indicates risk_off.
- Use only the closed vocabulary below.

Closed vocabulary:
asset = sp500|nikkei|vix|ftse|gold|oil|eur_usd|usd_jpy|usd_cny|global_equity|macro|unknown
event_type = target_index_state|volatility_state|global_equity_state|safe_haven_state|energy_state|fx_state|macro_policy_state|forward_outlook|unknown
state_direction = up|down|stable|mixed|unknown
forward_direction = up|down|stable|mixed|unknown
horizon = past_window|next_day|short_term|unknown
evidence_role = descriptive_state|forward_looking|risk_regime|cross_asset_context|unknown
confidence = low|medium|high
polarity_for_target = support_up|support_down|support_stable|mixed|unknown
allowed_state_phrases = target_up|target_down|target_stable|target_mixed|volatility_up|volatility_down|volatility_stable|risk_on|risk_off|safe_haven_up|safe_haven_down|oil_demand_up|oil_demand_down|oil_supply_shock|fx_stress_up|fx_stress_down|macro_growth_up|macro_growth_down|policy_tightening|policy_easing|unknown

Return exactly this JSON shape:
{
  "schema_version": "timecap_finance_controlled_event_v1",
  "sample_id": "<sample_id>",
  "target_asset": "sp500|nikkei",
  "events": [
    {
      "asset": "sp500|nikkei|vix|ftse|gold|oil|eur_usd|usd_jpy|usd_cny|global_equity|macro|unknown",
      "event_type": "target_index_state|volatility_state|global_equity_state|safe_haven_state|energy_state|fx_state|macro_policy_state|forward_outlook|unknown",
      "state_direction": "up|down|stable|mixed|unknown",
      "forward_direction": "up|down|stable|mixed|unknown",
      "horizon": "past_window|next_day|short_term|unknown",
      "evidence_role": "descriptive_state|forward_looking|risk_regime|cross_asset_context|unknown",
      "polarity_for_target": "support_up|support_down|support_stable|mixed|unknown",
      "confidence": "low|medium|high",
      "state_phrase": "target_up|target_down|target_stable|target_mixed|volatility_up|volatility_down|volatility_stable|risk_on|risk_off|safe_haven_up|safe_haven_down|oil_demand_up|oil_demand_down|oil_supply_shock|fx_stress_up|fx_stress_down|macro_growth_up|macro_growth_down|policy_tightening|policy_easing|unknown",
      "rationale": "<short audit note; do not use this field for features>"
    }
  ],
  "aggregate": {
    "state_polarity_for_target": "support_up|support_down|support_stable|mixed|unknown",
    "forward_polarity_for_target": "support_up|support_down|support_stable|mixed|unknown",
    "risk_regime": "risk_on|risk_off|mixed|unknown",
    "confidence": "low|medium|high"
  }
}

Input:
{
  "sample_id": "<sample_id>",
  "target_asset": "<sp500_or_nikkei>",
  "prediction_date": "<date_if_available>",
  "summary": "<20-market-day summary text>"
}
```

## Example Notes

For a sentence such as `VIX decreased and market volatility declined`, output a
`volatility_state` event with `state_direction=down`,
`state_phrase=volatility_down`, and `polarity_for_target=support_up`.

For a sentence such as `S&P 500 showed an upward trend`, output a
`target_index_state` event with `state_direction=up`,
`state_phrase=target_up`, and `polarity_for_target=support_up`.

For a sentence such as `gold rose as investors sought safety`, output a
`safe_haven_state` event with `state_direction=up`,
`state_phrase=safe_haven_up`, and `polarity_for_target=support_down`.

For descriptive text without explicit outlook words such as `may signal`,
`expected`, `outlook`, `anticipate`, or `likely`, set
`forward_direction=unknown`.
