import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Try to import ultralytics
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    st.warning("⚠️ 未安装 Ultralytics YOLO，请使用以下命令安装：`pip install ultralytics`")

# Function to clean up resources
def cleanup_resources():
    """清理网络摄像头等资源"""
    if 'webcam_running' in st.session_state and st.session_state.webcam_running:
        st.session_state.webcam_running = False
        # 当 webcam_running 变为 False 时，网络摄像头将在检测循环中释放

# Page configuration
st.set_page_config(
    page_title="口罩检测系统",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-bottom: 1rem;
    }
    .stat-card {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1E88E5;
        margin-bottom: 1rem;
    }
    .detection-box {
        border: 2px solid #4CAF50;
        border-radius: 5px;
        padding: 0.5rem;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #FFF3CD;
        border: 1px solid #FFC107;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.title("⚙️ 配置")

    # Model selection
    st.subheader("模型设置")
    model_option = st.selectbox(
        "选择模型",
        ["best.pt (最佳权重)", "last.pt (最新权重)"],
        index=0
    )

    model_path = "model/weights/best.pt" if "best" in model_option else "model/weights/last.pt"

    # Confidence threshold
    confidence_threshold = st.slider(
        "置信度阈值",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="检测的最小置信度分数"
    )

    # IOU threshold
    iou_threshold = st.slider(
        "IOU阈值",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.05,
        help="非极大值抑制的交并比阈值"
    )

    # Detection options
    st.subheader("检测选项")
    show_labels = st.checkbox("显示标签", value=True)
    show_conf = st.checkbox("显示置信度", value=True)
    show_boxes = st.checkbox("显示边界框", value=True)

    # Color settings
    st.subheader("显示颜色")
    col1, col2 = st.columns(2)
    with col1:
        mask_color = st.color_picker("戴口罩颜色", "#4CAF50")
    with col2:
        no_mask_color = st.color_picker("未戴口罩颜色", "#F44336")

    st.divider()

    # About section
    st.subheader("ℹ️ 关于")
    st.markdown("""
    本应用使用 YOLO11 进行口罩检测。

    **功能特性：**
    - 图片上传与检测
    - 实时摄像头检测
    - 检测统计与分析
    - 导出检测结果

    **模型信息：**
    - YOLO11 架构
    - 基于口罩检测数据集训练
    - 针对实时性能优化
    """)

# Main content
st.markdown('<h1 class="main-header">😷 口罩检测系统</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666; font-size: 1.1rem;">使用 YOLO 深度学习模型检测图片和实时视频中的口罩佩戴情况</p>', unsafe_allow_html=True)

# Initialize session state
if 'detection_results' not in st.session_state:
    st.session_state.detection_results = []
if 'total_detections' not in st.session_state:
    st.session_state.total_detections = 0
if 'mask_count' not in st.session_state:
    st.session_state.mask_count = 0
if 'no_mask_count' not in st.session_state:
    st.session_state.no_mask_count = 0
if 'webcam_running' not in st.session_state:
    st.session_state.webcam_running = False
if 'model' not in st.session_state:
    st.session_state.model = None

# Main tabs
tab1, tab2, tab3 = st.tabs(["📷 图片检测", "🎥 实时检测", "📊 统计"])

with tab1:
    st.markdown('<h2 class="sub-header">图片上传与检测</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "上传图片",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="上传包含人脸的图片以检测口罩"
        )

        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="上传的图片", width="stretch")

            # Convert to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            # Detection button
            if st.button("🔍 检测口罩", type="primary", use_container_width=True):
                if not YOLO_AVAILABLE:
                    st.error("❌ 未安装 Ultralytics YOLO，请先安装。")
                elif not os.path.exists(model_path):
                    st.error(f"❌ 未找到模型文件：{model_path}")
                else:
                    with st.spinner("正在加载模型并进行检测..."):
                        try:
                            # Load model
                            model = YOLO(model_path)

                            # Run detection
                            results = model(
                                image_cv,
                                conf=confidence_threshold,
                                iou=iou_threshold,
                                verbose=False
                            )

                            # Process results
                            result = results[0]
                            detections = []

                            # Draw detections on image
                            annotated_image = image_cv.copy()

                            for box in result.boxes:
                                conf = float(box.conf[0])
                                cls = int(box.cls[0])

                                class_name = "已戴口罩" if cls == 0 else "未戴口罩"
                                display_name = "mask" if cls == 0 else "no_mask"
                                color = (0, 255, 0) if cls == 0 else (0, 0, 255)

                                x1, y1, x2, y2 = map(int, box.xyxy[0])

                                if show_boxes:
                                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

                                if show_labels:
                                    label = f"{display_name}"
                                    if show_conf:
                                        label += f" {conf:.2f}"

                                    (text_width, text_height), baseline = cv2.getTextSize(
                                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                                    )

                                    cv2.rectangle(
                                        annotated_image,
                                        (x1, y1 - text_height - 10),
                                        (x1 + text_width, y1),
                                        color,
                                        -1
                                    )

                                    cv2.putText(
                                        annotated_image,
                                        label,
                                        (x1, y1 - 5),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.5,
                                        (255, 255, 255),
                                        2
                                    )

                                detections.append({
                                    "class": class_name,
                                    "confidence": conf,
                                    "bbox": [x1, y1, x2, y2],
                                    "area": (x2 - x1) * (y2 - y1)
                                })

                            # Update statistics
                            mask_count = sum(1 for d in detections if d["class"] == "已戴口罩")
                            no_mask_count = sum(1 for d in detections if d["class"] == "未戴口罩")

                            st.session_state.detection_results.extend(detections)
                            st.session_state.total_detections += len(detections)
                            st.session_state.mask_count += mask_count
                            st.session_state.no_mask_count += no_mask_count

                            # Convert back to PIL for display
                            annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
                            annotated_pil = Image.fromarray(annotated_image_rgb)

                            with col2:
                                st.image(annotated_pil, caption="检测结果", width="stretch")

                                # Display detection summary
                                st.markdown("### 检测摘要")

                                summary_col1, summary_col2, summary_col3 = st.columns(3)
                                with summary_col1:
                                    st.metric("总检测数", len(detections))
                                with summary_col2:
                                    st.metric("已戴口罩", mask_count, delta=f"+{mask_count}")
                                with summary_col3:
                                    st.metric("未戴口罩", no_mask_count, delta=f"+{no_mask_count}")

                                # Show detailed detections
                                if detections:
                                    st.markdown("### 详细检测结果")
                                    for i, det in enumerate(detections, 1):
                                        status_icon = "✅" if det["class"] == "已戴口罩" else "❌"
                                        st.markdown(f"""
                                        <div class="detection-box">
                                            <strong>检测 {i}：</strong> {status_icon} {det['class']}<br>
                                            <strong>置信度：</strong> {det['confidence']:.2%}<br>
                                            <strong>边界框：</strong> {det['bbox']}<br>
                                            <strong>面积：</strong> {det['area']} 像素
                                        </div>
                                        """, unsafe_allow_html=True)

                                # Export option
                                if st.button("💾 保存结果", use_container_width=True):
                                    # Create results directory if not exists
                                    os.makedirs("results", exist_ok=True)

                                    # Save annotated image
                                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                                    result_path = f"results/detection_{timestamp}.jpg"
                                    annotated_pil.save(result_path)

                                    # Save detection data
                                    df = pd.DataFrame(detections)
                                    csv_path = f"results/detection_{timestamp}.csv"
                                    df.to_csv(csv_path, index=False)

                                    st.success(f"✅ 结果已保存至 {result_path} 和 {csv_path}")

                        except Exception as e:
                            st.error(f"❌ 检测过程中出错：{str(e)}")

    with col2:
        if uploaded_file is None:
            st.info("👈 请上传图片开始检测")
            # Display sample image or instructions
            st.markdown("""
            <div class="warning-box">
            <strong>📋 使用说明：</strong>
            <ol>
                <li>使用左侧的文件上传器上传图片</li>
                <li>点击"检测口罩"按钮</li>
                <li>查看检测结果和统计信息</li>
                <li>如需调整，可在侧边栏修改检测参数</li>
            </ol>
            </div>
            """, unsafe_allow_html=True)

with tab2:
    st.markdown('<h2 class="sub-header">实时摄像头检测</h2>', unsafe_allow_html=True)

    st.warning("⚠️ 实时检测需要摄像头访问权限，可能会影响性能。")

    col1, col2 = st.columns([2, 1])

    with col1:
        # Webcam feed placeholder
        frame_placeholder = st.empty()

        # Stats placeholder
        stats_placeholder = st.empty()

        # Control buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            start_button = st.button("▶️ 启动摄像头", type="primary", use_container_width=True)
        with col_btn2:
            stop_button = st.button("⏹️ 停止摄像头", type="secondary", use_container_width=True)

        if start_button:
            if not YOLO_AVAILABLE:
                st.error("❌ 未安装 Ultralytics YOLO，请先安装。")
            elif not os.path.exists(model_path):
                st.error(f"❌ 未找到模型文件：{model_path}")
            else:
                st.session_state.webcam_running = True
                st.info("正在启动摄像头，请等待初始化...")

                # Load model if not already loaded
                if st.session_state.model is None:
                    with st.spinner("正在加载 YOLO 模型..."):
                        try:
                            st.session_state.model = YOLO(model_path)
                            st.success("✅ 模型加载成功！")
                        except Exception as e:
                            st.error(f"❌ 模型加载失败：{str(e)}")
                            st.session_state.webcam_running = False

        if stop_button:
            st.session_state.webcam_running = False
            st.info("摄像头已停止。")
            frame_placeholder.empty()
            stats_placeholder.empty()

        # Real-time detection loop
        if st.session_state.webcam_running and st.session_state.model is not None:
            try:
                # Initialize webcam
                cap = cv2.VideoCapture(0)

                if not cap.isOpened():
                    st.error("❌ 无法访问摄像头，请检查摄像头权限。")
                    st.session_state.webcam_running = False
                else:
                    # Set camera properties
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                    # FPS calculation
                    fps_start_time = time.time()
                    fps_frame_count = 0
                    fps = 0

                    while st.session_state.webcam_running:
                        # Read frame
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("⚠️ 从摄像头读取帧失败")
                            break

                        # Run detection
                        results = st.session_state.model(
                            frame,
                            conf=confidence_threshold,
                            iou=iou_threshold,
                            verbose=False
                        )

                        # Process results
                        result = results[0]
                        detections = []

                        # Draw detections on frame
                        annotated_frame = frame.copy()

                        for box in result.boxes:
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])

                            class_name = "已戴口罩" if cls == 0 else "未戴口罩"
                            display_name = "mask" if cls == 0 else "no_mask"
                            color = (0, 255, 0) if cls == 0 else (0, 0, 255)

                            x1, y1, x2, y2 = map(int, box.xyxy[0])

                            if show_boxes:
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

                            if show_labels:
                                label = f"{display_name}"
                                if show_conf:
                                    label += f" {conf:.2f}"

                                (text_width, text_height), baseline = cv2.getTextSize(
                                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                                )

                                cv2.rectangle(
                                    annotated_frame,
                                    (x1, y1 - text_height - 10),
                                    (x1 + text_width, y1),
                                    color,
                                    -1
                                )

                                cv2.putText(
                                    annotated_frame,
                                    label,
                                    (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    2
                                )

                            detections.append({
                                "class": class_name,
                                "confidence": conf,
                                "bbox": [x1, y1, x2, y2]
                            })

                        # Update statistics
                        mask_count = sum(1 for d in detections if d["class"] == "已戴口罩")
                        no_mask_count = sum(1 for d in detections if d["class"] == "未戴口罩")

                        # Update session state
                        st.session_state.detection_results.extend(detections)
                        st.session_state.total_detections += len(detections)
                        st.session_state.mask_count += mask_count
                        st.session_state.no_mask_count += no_mask_count

                        # Calculate FPS
                        fps_frame_count += 1
                        if time.time() - fps_start_time >= 1.0:
                            fps = fps_frame_count
                            fps_frame_count = 0
                            fps_start_time = time.time()

                        # Add FPS and stats to frame
                        cv2.putText(annotated_frame, f"FPS: {fps}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.putText(annotated_frame, f"戴口罩: {mask_count}", (10, 60),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(annotated_frame, f"未戴口罩: {no_mask_count}", (10, 90),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                        # Convert BGR to RGB for Streamlit
                        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

                        # Display frame
                        frame_placeholder.image(annotated_frame_rgb, channels="RGB",
                                               width="stretch", caption="实时检测")

                        # Display real-time stats
                        with stats_placeholder.container():
                            st.markdown("### 实时统计")
                            col_stat1, col_stat2, col_stat3 = st.columns(3)
                            with col_stat1:
                                st.metric("当前帧率", fps)
                            with col_stat2:
                                st.metric("当前戴口罩人数", mask_count)
                            with col_stat3:
                                st.metric("当前未戴口罩人数", no_mask_count)

                        # Small delay to control frame rate
                        time.sleep(0.03)  # ~30 FPS

                    # Release webcam when stopped
                    cap.release()

            except Exception as e:
                st.error(f"❌ 摄像头检测出错：{str(e)}")
                st.session_state.webcam_running = False

    with col2:
        st.markdown("### 实时统计")
        st.metric("目标帧率", "30")
        st.metric("处理延迟", "< 50毫秒")
        st.metric("模型推理时间", "约10-20毫秒")

        st.markdown("### 使用提示")
        st.markdown("""
        - 确保光线充足
        - 正对摄像头
        - 移除面部遮挡物
        - 保持适当距离（1-2米）
        - 完成后点击"停止摄像头"
        """)

        st.markdown("### 状态")
        if st.session_state.webcam_running:
            st.success("✅ 摄像头运行中")
        else:
            st.info("⏸️ 摄像头已停止")

with tab3:
    st.markdown('<h2 class="sub-header">检测统计与分析</h2>', unsafe_allow_html=True)

    if st.session_state.total_detections == 0:
        st.info("暂无检测数据，请先上传图片进行检测！")
    else:
        col1, col2 = st.columns(2)

        with col1:
            # Overall statistics
            st.markdown("### 总体统计")

            stats_data = {
                "指标": ["总检测数", "已戴口罩", "未戴口罩", "口罩佩戴率"],
                "数值": [
                    str(st.session_state.total_detections),
                    str(st.session_state.mask_count),
                    str(st.session_state.no_mask_count),
                    f"{(st.session_state.mask_count / st.session_state.total_detections * 100):.1f}%"
                ]
            }

            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df, width="stretch", hide_index=True)

        with col2:
            # Pie chart for mask vs no-mask
            labels = ['戴口罩', '未戴口罩']
            values = [st.session_state.mask_count, st.session_state.no_mask_count]
            colors = ['#4CAF50', '#F44336']

            fig = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                hole=.3,
                marker_colors=colors
            )])

            fig.update_layout(
                title="口罩检测分布",
                showlegend=True,
                height=300
            )

            st.plotly_chart(fig, width="stretch")

        # Recent detections table
        st.markdown("### 最近检测记录")

        if st.session_state.detection_results:
            # Get last 10 detections
            recent_detections = st.session_state.detection_results[-10:]
            recent_df = pd.DataFrame(recent_detections)
            
            # Rename columns
            recent_df = recent_df.rename(columns={
                "class": "类别",
                "confidence": "置信度",
                "bbox": "边界框",
                "area": "面积"
            })
            
            # Format confidence as percentage
            recent_df['置信度'] = recent_df['置信度'].apply(lambda x: f"{x:.1%}")
            # Translate class names
            recent_df['类别'] = recent_df['类别'].apply(lambda x: "戴口罩" if x == "已戴口罩" else "未戴口罩")

            st.dataframe(recent_df, width="stretch")

            # Export all data
            if st.button("📥 导出所有检测数据", use_container_width=True):
                all_df = pd.DataFrame(st.session_state.detection_results)
                csv_path = "results/all_detections.csv"
                all_df.to_csv(csv_path, index=False)
                st.success(f"✅ 所有检测数据已导出至 {csv_path}")

        # Clear data button
        if st.button("🗑️ 清除所有数据", type="secondary", use_container_width=True):
            st.session_state.detection_results = []
            st.session_state.total_detections = 0
            st.session_state.mask_count = 0
            st.session_state.no_mask_count = 0
            st.rerun()


# Clean up resources on page unload
cleanup_resources()

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>口罩检测系统 v1.0 | 基于 YOLO11 | Streamlit 界面</p>
    <p>用于安全监控与合规检查</p>
</div>
""", unsafe_allow_html=True)