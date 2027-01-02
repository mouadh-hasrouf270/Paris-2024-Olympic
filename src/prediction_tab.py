import time

import gradio as gr
import plotly.graph_objects as go

from src.features import build_dataset, country_defaults
from src.monitor import Monitor
from src.predict import load_model


def explanation_chart(result):
    items = list(reversed(result["contributions"]))
    labels = [
        f"{item['feature']}: {'unknown' if item['value'] is None else item['value']}" for item in items
    ]
    values = [item["contribution"] for item in items]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=["#2a9d8f" if value >= 0 else "#e76f51" for value in values],
            text=[f"{value:+.2f}" for value in values],
        )
    )
    figure.update_layout(
        title="What pushed this prediction up or down (SHAP, log-odds)", height=400, xaxis_title="Contribution"
    )
    return figure


def result_card(result, metadata):
    verdict = "Likely medallist" if result["medal"] else "Medal unlikely"
    ratio = result["probability"] / metadata["base_rate"]
    return (
        "<div style='padding:16px;border-radius:12px;border:1px solid var(--border-color-primary)'>"
        f"<div style='font-size:34px;font-weight:700'>{result['probability']:.1%}</div>"
        f"<div>Estimated probability of winning a medal</div><h3>{verdict}</h3>"
        f"<div>{ratio:.1f} times the average athlete ({metadata['base_rate']:.1%}). "
        f"Decision threshold: {metadata['threshold']:.1%}.</div></div>"
    )


def model_summary(metadata):
    repeated = metadata["repeated_splits"]
    return (
        f"LightGBM classifier. ROC-AUC {repeated['roc_auc_mean']:.2f} ± {repeated['roc_auc_std']:.2f} over "
        f"{repeated['splits']} splits (0.50 is random). It uses only information known before the Games, "
        "so treat the result as an estimate with wide uncertainty."
    )


def status_text(monitor):
    drift = monitor.drift()
    if not drift["predictions"]:
        return "No predictions in this session yet."
    text = (
        f"Last {drift['predictions']} predictions: mean probability {drift['mean_probability']:.1%}, "
        f"shift from training {drift['mean_shift']:+.1%}."
    )
    if "psi" in drift:
        text += f" Population stability index {drift['psi']:.2f}."
    return text


def clean_height(value):
    if not value:
        return None
    if not 120 <= value <= 240:
        raise gr.Error("Height must be between 120 and 240 cm, or 0 if unknown.")
    return value


def build(athletes, medallists):
    model = load_model()
    if model is None:
        gr.Markdown("No trained model found. Run `python -m src.train` and restart the application.")
        return

    metadata = model.metadata
    data = build_dataset(athletes, medallists)
    monitor = Monitor(metadata["reference"], model.version)
    countries = sorted(
        {(f"{name} ({code})", code) for name, code in athletes[["country", "country_code"]].values.tolist()}
    )
    sports = metadata["categories"]["sport"]
    squad, delegation = country_defaults(data, "ALG", "Athletics", "Male")

    gr.Markdown(model_summary(metadata) + " The dashboard filters do not apply to this tab.")
    with gr.Row():
        with gr.Column():
            sport = gr.Dropdown(sports, value="Athletics", label="Sport")
            country = gr.Dropdown(countries, value="ALG", label="Country (NOC)")
            gender = gr.Radio(metadata["categories"]["gender"], value="Male", label="Gender")
            age = gr.Slider(12, 70, value=25, step=1, label="Age")
            height = gr.Number(value=0, label="Height in cm (0 if unknown)")
        with gr.Column():
            events = gr.Slider(1, metadata["max_events"], value=1, step=1, label="Events entered")
            squad_size = gr.Slider(
                1, int(data["squad_size"].max()), value=squad, step=1, label="Athletes from this country, sport and gender"
            )
            delegation_size = gr.Slider(
                1, int(data["delegation_size"].max()), value=delegation, step=1, label="Country delegation size"
            )
            button = gr.Button("Predict", variant="primary")

    card = gr.HTML()
    chart = gr.Plot(show_label=False)
    prediction_id = gr.State(None)
    with gr.Row():
        helpful = gr.Button("Helpful", interactive=False)
        unhelpful = gr.Button("Not helpful", interactive=False)
    feedback_status = gr.Markdown()
    status = gr.Markdown()

    def fill_country(country_code, sport_name, gender_name):
        return country_defaults(data, country_code, sport_name, gender_name)

    def run_prediction(sport_name, country_code, gender_name, age_value, height_value, event_count, squad_value, size):
        started = time.perf_counter()
        inputs = {
            "sport": sport_name,
            "gender": gender_name,
            "age": age_value,
            "height": clean_height(height_value),
            "events_entered": event_count,
            "squad_size": squad_value,
            "delegation_size": size,
        }
        result = model.predict(inputs)
        latency = (time.perf_counter() - started) * 1000
        identifier = monitor.log_prediction({**inputs, "country_code": country_code}, result["probability"], latency)
        return (
            result_card(result, metadata),
            explanation_chart(result),
            identifier,
            gr.update(interactive=True),
            gr.update(interactive=True),
            "",
            status_text(monitor),
        )

    def send_feedback(identifier, value):
        monitor.log_feedback(identifier, value)
        return "Feedback recorded.", gr.update(interactive=False), gr.update(interactive=False)

    gr.on(
        [country.change, sport.change, gender.change],
        fill_country, [country, sport, gender], [squad_size, delegation_size],
    )
    button.click(
        run_prediction,
        [sport, country, gender, age, height, events, squad_size, delegation_size],
        [card, chart, prediction_id, helpful, unhelpful, feedback_status, status],
    )
    feedback_outputs = [feedback_status, helpful, unhelpful]
    helpful.click(lambda identifier: send_feedback(identifier, True), prediction_id, feedback_outputs)
    unhelpful.click(lambda identifier: send_feedback(identifier, False), prediction_id, feedback_outputs)
