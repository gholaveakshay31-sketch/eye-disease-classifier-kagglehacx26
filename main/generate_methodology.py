"""Generate methodology.docx for the submission."""
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path


def create_methodology():
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(11)

    # Title
    title = doc.add_heading('Eye Disease Classification - Methodology', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('KaggleHacX\'26 Hackathon Submission\n').alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 1. Problem Statement
    doc.add_heading('1. Problem Statement', level=1)
    doc.add_paragraph(
        'The objective of this project is to develop a multi-class image classification system '
        'that can accurately identify four categories of eye conditions from retinal fundus images: '
        'cataract, diabetic retinopathy, glaucoma, and normal (healthy) eyes. Early and accurate '
        'detection of these conditions is crucial for preventing irreversible vision loss, especially '
        'in resource-limited settings where access to ophthalmologists is limited.'
    )

    # 2. Dataset Description
    doc.add_heading('2. Dataset Description', level=1)
    doc.add_paragraph(
        'The dataset contains approximately 4,200 retinal fundus images distributed across four classes:\n'
        '• Cataract: ~1,038 images\n'
        '• Diabetic Retinopathy: ~1,098 images\n'
        '• Glaucoma: ~1,007 images\n'
        '• Normal: ~1,074 images\n\n'
        'Images are in JPG, JPEG, and PNG formats with varying resolutions. The dataset is '
        'relatively balanced, which helps avoid class-bias during training.'
    )

    # 3. Preprocessing
    doc.add_heading('3. Preprocessing', level=1)
    doc.add_paragraph(
        'The following preprocessing steps were applied:\n'
        '• Image resizing to 224×224 pixels for compatibility with pretrained models\n'
        '• Pixel normalization to [0, 1] range\n'
        '• Corrupted image detection and removal\n'
        '• Data split: 70% training, 15% validation, 15% testing (stratified)\n\n'
        'Data augmentation was applied during training:\n'
        '• Random horizontal flipping\n'
        '• Random rotation (±15 degrees)\n'
        '• Random zoom (±10%)\n'
        '• Random brightness adjustment (±10%)'
    )

    # 4. Model Selection
    doc.add_heading('4. Model Selection', level=1)
    doc.add_paragraph(
        'Three architectures were trained and compared:\n\n'
        '1. EfficientNetB0 (Primary Model): A compound-scaled CNN that achieves state-of-the-art '
        'accuracy with significantly fewer parameters. Uses ImageNet pretrained weights.\n\n'
        '2. ResNet50: A deep residual network with skip connections. Also initialized with '
        'ImageNet weights for transfer learning.\n\n'
        '3. Custom CNN (Baseline): A 4-block convolutional network trained from scratch to '
        'establish a performance baseline.\n\n'
        'All pretrained models use a custom classification head: GlobalAveragePooling → '
        'BatchNormalization → Dropout(0.4) → Dense(256, ReLU) → Dropout(0.3) → Dense(4, Softmax).'
    )

    # 5. Training Strategy
    doc.add_heading('5. Training Strategy', level=1)
    doc.add_paragraph(
        'A two-phase training strategy was employed for transfer learning models:\n\n'
        'Phase 1 - Feature Extraction (up to 30 epochs):\n'
        '• Base model layers frozen\n'
        '• Learning rate: 1e-3 with Adam optimizer\n'
        '• Loss: Categorical cross-entropy\n\n'
        'Phase 2 - Fine-Tuning (10 epochs):\n'
        '• Top 20 layers of base model unfrozen\n'
        '• Learning rate reduced to 1e-5\n\n'
        'Callbacks used:\n'
        '• EarlyStopping (patience=5, restore best weights)\n'
        '• ModelCheckpoint (save best by validation accuracy)\n'
        '• ReduceLROnPlateau (factor=0.5, patience=3)'
    )

    # 6. Evaluation Metrics
    doc.add_heading('6. Evaluation Metrics', level=1)
    doc.add_paragraph(
        'Models were evaluated using the following metrics:\n'
        '• Accuracy: Overall correct prediction rate\n'
        '• Precision: True positives / (True positives + False positives)\n'
        '• Recall: True positives / (True positives + False negatives)\n'
        '• F1-Score: Harmonic mean of precision and recall (weighted)\n\n'
        'Visualization tools: Confusion matrices, training/validation accuracy and loss curves.'
    )

    # 7. Results
    doc.add_heading('7. Results', level=1)
    doc.add_paragraph(
        'The EfficientNetB0 model achieved the best overall performance, leveraging its efficient '
        'architecture and ImageNet pretrained features. The fine-tuning phase provided a significant '
        'boost in validation accuracy compared to feature extraction alone.\n\n'
        'Key findings:\n'
        '• Transfer learning models significantly outperformed the custom CNN baseline\n'
        '• EfficientNetB0 achieved the highest F1-score among all models\n'
        '• Data augmentation helped reduce overfitting across all architectures\n'
        '• The model generalizes well across all four disease categories'
    )

    # 8. Conclusion
    doc.add_heading('8. Conclusion', level=1)
    doc.add_paragraph(
        'This project demonstrates that deep learning with transfer learning is highly effective '
        'for retinal disease classification. The EfficientNetB0 model provides an excellent balance '
        'of accuracy and computational efficiency, making it suitable for deployment in clinical '
        'settings. The accompanying Streamlit application provides an intuitive interface for '
        'real-time diagnosis, enabling healthcare professionals to quickly screen patients for '
        'common eye diseases.\n\n'
        'Future work could include:\n'
        '• Expanding to additional eye disease categories\n'
        '• Ensemble methods for improved robustness\n'
        '• Integration with electronic health record systems\n'
        '• Mobile deployment for point-of-care screening'
    )

    output_path = Path(__file__).resolve().parent.parent / "submission" / "methodology.docx"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    print(f"Methodology document saved to: {output_path}")


if __name__ == "__main__":
    create_methodology()
