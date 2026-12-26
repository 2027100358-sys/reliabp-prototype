import sys
import pandas as pd
import numpy as np
import joblib
import streamlit as st

st.set_page_config(page_title="RELIABP Dashboard", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load("models.joblib")

bundle = load_bundle()
models = {
    "Decision Tree": bundle["dt"],
    "Random Forest": bundle["rf"],
    "ANN (MLP)": bundle["ann"],
}
scaler = bundle["scaler"]
feat_cols = bundle["feat_cols"]

if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

ACTIONS = {
    "Routine Reading": "Routine review / continue monitoring.",
    "Uncertain Reading": "Repeat reading under standardized conditions before clinical interpretation.",
    "Heat-Context Affected": "Context flag only (heat may raise or lower BP). Repeat under standardized indoor conditions.",
    "Activity-Context Affected": "Reading may be affected by recent activity — repeat after ≥5 minutes rest.",
    "Repeat Measurement Recommended": "Measurement conditions suboptimal — repeat under standard conditions.",
    "Doctor-Report Event": "Escalate to physician for clinical review.",
}

st.title("RELIABP: BP Event Reliability & Classification Dashboard")
st.caption(
    "Synthetic 30,000-event dataset (rule-based simulation) · TRL 4 prototype · "
    "For clinician review only, not a diagnostic or emergency device"
)

tab1, tab2, tab3 = st.tabs(
    ["Classify Event & Feedback", "Model Comparison & Evaluation", "About, Limitations & Success Criteria"]
)

with tab1:
    col1, col2 = st.columns([1, 1.15])

    with col1:
        st.subheader("1. Reading Input")

        systolic = st.number_input("Systolic BP (mmHg)", 60, 260, 162)
        diastolic = st.number_input("Diastolic BP (mmHg)", 30, 180, 96)
        hr = st.number_input("Heart rate (bpm)", 30, 220, 88)
        age = st.number_input("Age (years)", 0, 120, 52)
        sex = st.selectbox("Sex", ["Male", "Female"])

        htn = st.selectbox(
            "Hypertension status",
            ["Normotensive", "Elevated", "Stage 1", "Stage 2", "Uncontrolled"],
        )

        posture = st.selectbox(
            "Body position",
            ["Sitting", "Semi-recumbent", "Standing", "Supine"],
        )

        env = st.selectbox("Environment", ["Indoor", "Outdoor"])
        activity = st.selectbox(
            "Activity level",
            ["Resting / Sedentary", "Light", "Moderate", "Vigorous"],
        )

        ambient = st.number_input("Ambient temperature (°C)", -10, 60, 41)
        outdoor = st.number_input("Outdoor temperature (°C)", -10, 60, 44)
        humidity = st.number_input("Relative humidity (%)", 0, 100, 18)
        steps = st.number_input("Steps, last 30 min", 0, 5000, 120)
        prev_bp = st.number_input("Previous BP measurements count", 0, 500, 10)

        st.divider()
        st.subheader("Symptoms & Clinical Context")
        st.caption(
            "Rule-based clinical context layer — informs triage, safety overrides, and summary only; "
            "not part of the trained classifier."
        )

        st.markdown("**Presenting symptoms (red flags)**")
        sym_chest = st.checkbox("Chest pain")
        sym_sob = st.checkbox("Shortness of breath")
        sym_neuro = st.checkbox("Severe headache / vision changes / confusion")

        symptoms = []
        if sym_chest:
            symptoms.append("chest pain")
        if sym_sob:
            symptoms.append("shortness of breath")
        if sym_neuro:
            symptoms.append("severe headache / vision changes / confusion")

        st.markdown("**Pre-existing conditions**")
        cond_dm = st.checkbox("Diabetes")
        cond_ckd = st.checkbox("Chronic kidney disease")
        cond_cvd = st.checkbox("Prior stroke / heart attack")
        cond_preg = st.checkbox("Pregnant")

        conditions = []
        if cond_dm:
            conditions.append("diabetes")
        if cond_ckd:
            conditions.append("chronic kidney disease")
        if cond_cvd:
            conditions.append("prior stroke/MI")
        if cond_preg:
            conditions.append("pregnancy")

        med_status = st.selectbox(
            "Antihypertensive medication status",
            [
                "Not prescribed",
                "Prescribed — adherent",
                "Prescribed — missed / uncontrolled",
            ],
        )

    with col2:
        st.subheader("2. Measurement-Quality Checklist (Full 9 Items)")
        st.caption(
            "Full 9-item clinical checklist shown for interpretation. "
            "The trained classifier uses the 4-item subset recorded in the synthetic training dataset."
        )

        chk_cuff = st.checkbox("1. Correct cuff size for arm circumference", True)
        chk_bare = st.checkbox("2. Cuff on bare upper arm", True)
        chk_arm = st.checkbox("3. Arm supported at heart level", True)
        chk_back = st.checkbox("4. Seated / semi-recumbent with back supported", True)
        chk_feet = st.checkbox("5. Feet flat on floor / footstool", False)
        chk_legs = st.checkbox("6. Legs uncrossed", True)
        chk_talk = st.checkbox("7. No talking or phone use during measurement", True)
        chk_rest = st.checkbox("8. Rested ≥ 5 minutes before reading", False)
        chk_stim = st.checkbox("9. No recent caffeine, exercise, smoking, or alcohol", True)

        checklist_items = [
            chk_cuff, chk_bare, chk_arm, chk_back, chk_feet,
            chk_legs, chk_talk, chk_rest, chk_stim,
        ]

        mqs_full = (sum(int(x) for x in checklist_items) / 9) * 100

        if mqs_full >= 80:
            mqs_band = "Acceptable measurement quality"
        elif mqs_full >= 50:
            mqs_band = "Moderate uncertainty"
        else:
            mqs_band = "Repeat measurement recommended"

        st.metric("Full 9-item Clinical MQS", f"{mqs_full:.0f} / 100")
        st.info(f"Interpretation: **{mqs_band}**")

        # 4-item subset aligned to trained model
        arm_ok = int(chk_arm)
        posture_ok = int(posture in ["Sitting", "Semi-recumbent"])
        rest_ok = int(chk_rest)
        talk_ok = int(chk_talk)
        model_quality_score = (arm_ok + posture_ok + rest_ok + talk_ok) / 4 * 100

        st.metric(
            "Classifier input score (4-item subset used in training)",
            f"{model_quality_score:.0f} / 100",
        )
        st.caption(
            "Training data captured only posture, arm support, rest ≥ 5 min, and no talking. "
            "The full 9-item MQS is shown for clinical interpretation; it does not change the trained model input."
        )

        sex_code = 1 if sex == "Female" else 0
        env_code = 1 if env == "Outdoor" else 0
        activity_code = {
            "Resting / Sedentary": 0,
            "Light": 1,
            "Moderate": 2,
            "Vigorous": 3,
        }[activity]
        htn_code = {
            "Normotensive": 0,
            "Elevated": 1,
            "Stage 1": 2,
            "Stage 2": 3,
            "Uncontrolled": 4,
        }[htn]

        row = {
            "age_years": age,
            "sex_code": sex_code,
            "systolic_bp_mmhg": systolic,
            "diastolic_bp_mmhg": diastolic,
            "heart_rate_bpm": hr,
            "ambient_temperature_c": ambient,
            "outdoor_temperature_c": outdoor,
            "relative_humidity_pct": humidity,
            "env_code": env_code,
            "activity_code": activity_code,
            "step_count_last_30min": steps,
            "arm_ok": arm_ok,
            "posture_ok": posture_ok,
            "rest_ok": rest_ok,
            "talk_ok": talk_ok,
            "quality_score": model_quality_score,
            "hypertension_code": htn_code,
            "previous_bp_measurements_count": prev_bp,
            "prior_alerts_count": 0,
        }

        X = pd.DataFrame([row])[feat_cols]

        st.subheader("3. Model Prediction")
        model_name = st.selectbox(
            "Choose model",
            list(models.keys()),
            index=1,  # Default to Random Forest (highest accuracy)
            help="Random Forest achieved highest held-out accuracy (92.4%). Decision Tree was used in the initial client-side HTML prototype."
        )
        model = models[model_name]

        X_in = scaler.transform(X) if model_name == "ANN (MLP)" else X
        pred = model.predict(X_in)[0]
        probs = model.predict_proba(X_in)[0]
        classes = model.classes_

        prob_df = pd.DataFrame({"Category": classes, "Probability": probs}).sort_values(
            "Probability", ascending=False
        )
        prob_df["Probability"] = prob_df["Probability"].map(lambda x: f"{x*100:.1f}%")

        st.dataframe(prob_df, use_container_width=True)

        # Transparent threshold baseline
        if systolic >= 180 or diastolic >= 120:
            base_pred = "Doctor-Report Event"
        elif model_quality_score < 50:
            base_pred = "Repeat Measurement Recommended"
        elif outdoor > 38 and systolic > 140:
            base_pred = "Heat-Context Affected"
        elif activity_code > 0 and steps > 300:
            base_pred = "Activity-Context Affected"
        else:
            base_pred = "Routine Reading"

        # ============================================================
        # HARD CLINICAL SAFETY OVERRIDES (precede ML & context labels)
        # ============================================================
        severe_crisis = (systolic >= 180) or (diastolic >= 120)
        diastolic_crisis = (diastolic >= 120)
        red_flags = len(symptoms) > 0
        pregnancy_urgent = cond_preg and (systolic >= 140 or diastolic >= 90)
        uncontrolled_med_high = (
            med_status == "Prescribed — missed / uncontrolled"
            and (systolic >= 160 or diastolic >= 100)
        )

        override_active = False
        override_reasons = []

        if severe_crisis:
            override_active = True
            override_reasons.append(
                f"Crisis threshold met (SBP ≥ 180 or DBP ≥ 120; current {systolic}/{diastolic} mmHg)"
            )
        if red_flags and (severe_crisis or systolic >= 140 or diastolic >= 90):
            override_active = True
            override_reasons.append(f"Red-flag symptoms ({', '.join(symptoms)}) with elevated BP")
        elif red_flags and not severe_crisis:
            # Even without high BP, chest pain/SOB/neuro symptoms require urgent clinician review
            override_active = True
            override_reasons.append(f"Red-flag symptoms reported ({', '.join(symptoms)})")
        if pregnancy_urgent:
            override_active = True
            override_reasons.append("Pregnancy with BP ≥ 140/90 mmHg")
        if uncontrolled_med_high:
            override_active = True
            override_reasons.append("Missed/uncontrolled medication with SBP ≥ 160 or DBP ≥ 100")

        if override_active:
            final_label = "Doctor-Report Event (Safety Override)"
            action_bucket = "ESCALATE NOW"
            if severe_crisis and red_flags:
                triage_level = "Immediate"
            elif severe_crisis or red_flags or pregnancy_urgent:
                triage_level = "Urgent" if not (severe_crisis and red_flags) else "Immediate"
            else:
                triage_level = "Urgent"
            triage_reason = "; ".join(override_reasons)
            recommended_action = "ESCALATE TO PHYSICIAN NOW — do not rely on routine/repeat classification alone."
        else:
            final_label = pred
            recommended_action = ACTIONS.get(pred, "Clinician review.")
            if pred == "Doctor-Report Event":
                action_bucket = "ESCALATE NOW"
                triage_level = "Urgent"
                triage_reason = "ML model flagged Doctor-Report Event (synthetic label definition SBP ≥ 180)"
            elif pred == "Repeat Measurement Recommended" or mqs_full < 50:
                action_bucket = "REPEAT / REASSESS"
                triage_level = "Repeat / Reassess"
                triage_reason = "Suboptimal measurement quality or model recommendation to repeat"
            else:
                action_bucket = "ROUTINE / TRACK"
                triage_level = "Routine"
                triage_reason = "No red-flag symptoms, no crisis threshold, and no override trigger"

        # Display raw ML prediction + safety override clearly
        if override_active:
            st.error(f"🚨 SAFETY OVERRIDE ACTIVE: **{final_label}**\n\nReasons: {triage_reason}")
            st.caption(f"Raw ML prediction ({model_name}): **{pred}** — overridden by clinical safety rules.")
        else:
            st.success(f"Predicted category: **{final_label}** (Model: {model_name})")

        st.info(
            f"Simple rule baseline predicts: **{base_pred}** "
            f"(overall baseline accuracy on test set: 48.0%)"
        )

        # Display action bucket & triage
        if triage_level == "Immediate":
            st.error(f"🚨 Action bucket: **{action_bucket}** | Triage: **{triage_level}** — {triage_reason}.")
        elif triage_level == "Urgent":
            st.warning(f"⚠️ Action bucket: **{action_bucket}** | Triage: **{triage_level}** — {triage_reason}.")
        elif triage_level == "Repeat / Reassess":
            st.info(f"🔁 Action bucket: **{action_bucket}** | Triage: **{triage_level}** — {triage_reason}.")
        else:
            st.success(f"✅ Action bucket: **{action_bucket}** | Triage: **{triage_level}** — {triage_reason}.")

        if diastolic_crisis:
            st.warning(
                "⚠️ Diastolic BP ≥ 120 mmHg alone meets clinical hypertensive crisis criteria, "
                "even when systolic BP < 180 mmHg."
            )
        if pred == "Doctor-Report Event" and not severe_crisis:
            st.warning(
                "⚠️ Model flagged Doctor-Report Event. Synthetic training labels define Doctor-Report by SBP ≥ 180 mmHg."
            )

        # Doctor-Ready Summary
        st.subheader("4. Doctor-Ready Summary")
        sym_text = ", ".join(symptoms) if symptoms else "None reported"
        cond_text = ", ".join(conditions) if conditions else "None reported"

        st.markdown(
            f"""
- **Reading:** {systolic}/{diastolic} mmHg, HR {hr} bpm
- **Posture:** {posture}
- **Context:** {env}, {ambient}°C ambient, {outdoor}°C outdoor, {humidity}% humidity, {activity}, steps last 30 min: {steps}
- **Full 9-item MQS:** {mqs_full:.0f}/100 ({mqs_band})
- **Classifier 4-item score:** {model_quality_score:.0f}/100
- **Symptoms:** {sym_text}
- **Pre-existing conditions:** {cond_text}
- **Medication status:** {med_status}
- **Raw ML prediction:** {pred} ({model_name})
- **Final category / override:** {final_label}
- **Rule baseline:** {base_pred}
- **Action bucket:** {action_bucket}
- **Triage suggestion:** {triage_level} — {triage_reason}
- **Recommended action:** {recommended_action}
"""
        )

    # Clinician Feedback Mechanism
    st.divider()
    st.subheader("5. Clinician Feedback")
    st.caption(
        "Was the predicted/final category correct? Feedback is logged for this session "
        "and exported as CSV to support future retraining."
    )

    fb_choice = st.radio(
        "Was the final category correct?",
        ["— select —", "✓ Correct", "✕ Incorrect"],
        horizontal=True,
    )

    corrected_label = final_label
    if fb_choice == "✕ Incorrect":
        corrected_label = st.selectbox(
            "Correct label in your judgment",
            [
                "Routine Reading",
                "Uncertain Reading",
                "Heat-Context Affected",
                "Activity-Context Affected",
                "Repeat Measurement Recommended",
                "Doctor-Report Event",
            ],
        )

    fb_comment = st.text_area(
        "Optional comment (e.g., missing context, would flag differently, etc.)",
        height=70,
    )

    if st.button("Log feedback"):
        if fb_choice == "— select —":
            st.warning("Please select ✓ Correct or ✕ Incorrect first.")
        else:
            st.session_state.feedback_log.append(
                {
                    "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
                    "reading": f"{systolic}/{diastolic}",
                    "model": model_name,
                    "raw_predicted": pred,
                    "final_label": final_label,
                    "override_active": override_active,
                    "correct": fb_choice == "✓ Correct",
                    "corrected_label": None if fb_choice == "✓ Correct" else corrected_label,
                    "comment": fb_comment.strip() or None,
                    "mqs_9": round(mqs_full),
                    "mqs_4": round(model_quality_score),
                    "action_bucket": action_bucket,
                    "triage": triage_level,
                }
            )
            st.success("Feedback logged for this session.")

    if st.session_state.feedback_log:
        fb_df = pd.DataFrame(st.session_state.feedback_log)
        st.dataframe(fb_df, use_container_width=True)

        st.download_button(
            "Export session feedback as CSV",
            data=fb_df.to_csv(index=False).encode("utf-8"),
            file_name="reliabp_clinician_feedback.csv",
            mime="text/csv",
        )

with tab2:
    st.subheader("Model Performance — 30,000 synthetic events, 80/20 split")

    perf = pd.DataFrame(
        [
            {
                "Model": "Decision Tree",
                "Accuracy (%)": 91.8,
                "CV Accuracy (%)": "91.5 ± 0.4",
                "Macro F1": 0.875,
                "Doctor-Report Recall (%)": 100.0,
            },
            {
                "Model": "Random Forest",
                "Accuracy (%)": 92.4,
                "CV Accuracy (%)": "92.0 ± 0.3",
                "Macro F1": 0.896,
                "Doctor-Report Recall (%)": 100.0,
            },
            {
                "Model": "ANN (MLP)",
                "Accuracy (%)": 91.3,
                "CV Accuracy (%)": "90.9 ± 0.5",
                "Macro F1": 0.796,
                "Doctor-Report Recall (%)": 42.9,
            },
            {
                "Model": "Simple Rule Baseline",
                "Accuracy (%)": 48.0,
                "CV Accuracy (%)": "—",
                "Macro F1": 0.435,
                "Doctor-Report Recall (%)": 100.0,
            },
        ]
    )

    st.dataframe(perf, use_container_width=True)

    st.caption(
        "Training details: 30,000 synthetic events; 80/20 stratified split (24,000 train / 6,000 test); "
        "StandardScaler fitted on training split only; 5-fold cross-validation. "
        "Decision Tree: max_depth=8, min_samples_leaf=25, class_weight='balanced'. "
        "Random Forest: 200 trees, max_depth=12, min_samples_leaf=10, class_weight='balanced'. "
        "ANN: two hidden layers (64, 32), early stopping. "
        "The initial client-side HTML prototype used the exported Decision Tree; the rebuilt Streamlit app defaults to Random Forest."
    )

    st.subheader("Class Distribution (n = 30,000)")
    dist = pd.DataFrame(
        [
            {"Category": "Routine Reading", "Count": 13034},
            {"Category": "Uncertain Reading", "Count": 12788},
            {"Category": "Activity-Context Affected", "Count": 1925},
            {"Category": "Repeat Measurement Recommended", "Count": 1666},
            {"Category": "Heat-Context Affected", "Count": 479},
            {"Category": "Doctor-Report Event", "Count": 108},
        ]
    )
    st.dataframe(dist, use_container_width=True)

    st.subheader("Evaluation Indices — Current vs. Needed")
    st.markdown(
        """
**Already reported**
- Accuracy, five-fold cross-validation accuracy, macro F1, Doctor-Report recall.
- Rule-baseline comparison (48.0% vs ~92%).

**Still needed for clinical validation**
- Doctor-Report **precision** and full **confusion matrix**.
- **Calibration** (Brier score, reliability curve).
- **Clinician agreement** on category assignment (target Cohen's κ ≥ 0.6).
- **Decision-impact** vignette study (does the system change repeat/escalate/routine decisions?).
- **False reassurance rate**: true Doctor-Report events misclassified as Routine/Heat/Activity.
- **MQS criterion validity**: correlation between MQS and actual BP measurement error (MAE).
- **Inter-rater reliability** of the 9-item checklist (Cohen's κ).
- **Sensitivity analysis** of MQS item weighting.
"""
    )

with tab3:
    st.subheader("Prototype Status & Limitations")
    st.markdown(
        """
- **TRL 4 prototype**: validated on synthetic data under controlled conditions.
- **Synthetic dataset**: 30,000 generated events (rule-based simulation; no real patient data); Doctor-Report = 108 events (~0.36%). Test set has ~21 Doctor-Report cases.
- **9-item MQS restored**: full clinical checklist; however, the trained classifier uses only the 4-item subset available in the synthetic dataset (posture, arm support, rest, talking). Cuff size, bare arm, feet flat, legs uncrossed, and recent stimulants are scored in the prototype MQS but were not model features.
- **Symptoms, pre-existing conditions, and medication status**: handled by a rule-based clinical context/triage layer, not the trained classifier.
- **Doctor-Report definition**: in the current synthetic labels, Doctor-Report is defined by systolic BP ≥ 180 mmHg. Diastolic ≥ 120 alone does not trigger the trained label and is handled by a separate **hard safety override** warning.
- **Safety overrides**: SBP ≥ 180 or DBP ≥ 120, red-flag symptoms, and pregnancy with BP ≥ 140/90 take precedence over ML/context labels.
- **Heat interpretation**: Heat effects on BP are bidirectional (vasodilation may lower BP; dehydration/medication effects may destabilize). "Heat-Context Affected" is a context flag prompting standardized repeat measurement, not a claim that heat always raises BP.
- **Not a diagnostic device**: single readings should not be used for diagnosis; home BP protocols and clinical risk assessment remain required.
- **Clinician evaluation**: 7 clinicians participated in demonstrations/discussions; 3 completed the structured survey (n = 3). Findings are exploratory and preliminary.
- **Decision support, not replacement**: clinician remains in the loop.

**Success criteria for future validation**
- Technical: macro F1 ≥ 0.85; calibrated probabilities; reproducible baseline comparison.
- Clinical: Doctor-Report sensitivity/specificity against full crisis criteria; clinician agreement κ ≥ 0.6; reduced false reassurance.
- Operational: acceptable alert burden (<15% routine readings flagged); workflow time reduction.
- Implementation: EMR integration feasibility, privacy compliance, prospective outcome evaluation.

**Research contribution & AI disclosure**
- A.M.S. designed the prototype, generated the synthetic dataset, trained/evaluated models, analyzed results, and drafted the manuscript. Dr. A.A. supervised the project. Generative AI tools were used for coding/editing assistance; all outputs were verified by the author.
"""
    )
