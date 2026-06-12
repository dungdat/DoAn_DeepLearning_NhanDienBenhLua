import gradio as gr
from ultralytics import YOLO
import cv2

model_v8 = YOLO('best-8.pt')
model_v12 = YOLO('best-12.pt')
print("Mô hình ok")

# Bộ 3 nhãn chuẩn
dict_benh = {
    "Chay_la": "Cháy lá",
    "binh_thuong": "Bình thường",
    "dom": "Đốm lá"
}

def predict_single_model(image_bgr, model):
    results = model(image_bgr)
    result = results[0]
    
    # Vẽ khung
    annotated_img = result.plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    # Lấy thông tin nhãn
    if len(result.boxes) > 0:
        info = []
        for box in result.boxes:
            name_en = result.names[int(box.cls[0])]
            name_vi = dict_benh.get(name_en, name_en)
            conf = float(box.conf[0]) * 100
            info.append(f"{name_vi}: {conf:.1f}%")
        text_output = "\n".join(info)
    else:
        text_output = "Không phát hiện đối tượng"
        
    return annotated_img_rgb, text_output

def kham_benh(image):
    if image is None:
        return None, "Chưa có ảnh", None, "Chưa có ảnh"
        
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    img_v8, txt_v8 = predict_single_model(image_bgr, model_v8)
    img_v12, txt_v12 = predict_single_model(image_bgr, model_v12)
    
    return img_v8, txt_v8, img_v12, txt_v12

# Giao diện 3 ô ngang hàng
with gr.Blocks() as demo:
    gr.Markdown("## Test So Sánh YOLOv8 và YOLOv12")
    
    with gr.Row():
        # Cột 1: Chứa input và nút bấm
        with gr.Column():
            input_img = gr.Image(type="numpy", label="Tải ảnh")
            btn = gr.Button("Chạy Model")
            
        # Cột 2: Chứa kết quả YOLOv8
        with gr.Column():
            out_img_v8 = gr.Image(label="YOLOv8")
            out_txt_v8 = gr.Textbox(label="Kết quả YOLOv8")
            
        # Cột 3: Chứa kết quả YOLOv12
        with gr.Column():
            out_img_v12 = gr.Image(label="YOLOv12")
            out_txt_v12 = gr.Textbox(label="Kết quả YOLOv12")

    btn.click(kham_benh, inputs=input_img, outputs=[out_img_v8, out_txt_v8, out_img_v12, out_txt_v12])

demo.launch()