import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image as PILImage

MODEL_PATH  = 'potato_disease_v2.keras'
IMAGE_SIZE  = 224
CLASS_NAMES = ['Early Blight', 'Healthy', 'Late Blight']
CLASS_EMOJI = {'Early Blight': '🟠', 'Healthy': '🟢', 'Late Blight': '🔴'}
CLASS_DESC  = {
    'Healthy'     : 'No disease detected. Plant looks great!',
    'Early Blight': 'Alternaria solani detected. Apply mancozeb fungicide promptly.',
    'Late Blight'  : 'Phytophthora infestans detected. Remove infected leaves; apply copper-based fungicide urgently.',
}

model = tf.keras.models.load_model(MODEL_PATH)

def predict(img):
    if img is None:
        return None, 'Please upload an image.'
    pil  = PILImage.fromarray(img).convert('RGB')
    arr  = np.array(pil.resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0
    pred = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    top_idx   = int(np.argmax(pred))
    top_class = CLASS_NAMES[top_idx]
    confidences = {
        f'{CLASS_EMOJI[cls]} {cls}': float(pred[i])
        for i, cls in enumerate(CLASS_NAMES)
    }
    advice = f'{CLASS_EMOJI[top_class]} **{top_class}** — {CLASS_DESC[top_class]}'
    return confidences, advice

css = (
    '.gradio-container{max-width:860px;margin:auto;font-family:Inter,sans-serif}'
    '.hero{background:linear-gradient(135deg,#1a5c2d,#2ecc71);border-radius:16px;'
    'padding:1.5rem;text-align:center;color:white;margin-bottom:1rem}'
    '.hero h1{font-size:clamp(1.4rem,4vw,2rem);margin:0 0 .3rem}'
    '.hero p{opacity:.9;margin:0;font-size:.95rem}'
)

with gr.Blocks(css=css, title='Potato Disease Detector') as demo:
    gr.HTML(
        '<div class="hero">'
        '<h1>🥔 Potato Disease Detector</h1>'
        '<p>AI-powered leaf analysis · Early Blight · Late Blight · Healthy</p>'
        '</div>'
    )
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(label='Upload Potato Leaf', type='numpy',
                                 sources=['upload', 'webcam'])
            btn = gr.Button('🔍 Analyse', variant='primary')
        with gr.Column():
            label_out  = gr.Label(num_top_classes=3, label='Prediction')
            advice_out = gr.Markdown(label='Advice')
    btn.click(fn=predict, inputs=img_input, outputs=[label_out, advice_out])
    img_input.change(fn=predict, inputs=img_input, outputs=[label_out, advice_out])
    gr.Markdown(
        '<p style="text-align:center;color:#aaa;font-size:.8rem">'
        'Potato Disease CNN v2 · PlantVillage · TensorFlow</p>'
    )

if __name__ == '__main__':
    demo.queue(max_size=20, default_concurrency_limit=2)
    demo.launch(server_port=7860, server_name='0.0.0.0', max_file_size='20mb', show_api=False)
