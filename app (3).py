
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
from torchvision import models, transforms
from PIL import Image
import os

st.set_page_config(
    page_title="NeuroQuantum AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {background-color: #0b1220; color: white;}
h1, h2, h3, p, label {color: white !important;}
[data-testid="stMetric"] {
    background: #17243a;
    padding: 20px;
    border-radius: 12px;
}
.stButton button {
    background: #2563eb;
    color: white;
    border-radius: 8px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    n_qubits = 4
    qdev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(qdev, interface="torch", diff_method="backprop")
    def quantum_circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    class HybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = models.efficientnet_b0(weights=None)
            self.backbone.classifier = nn.Identity()
            self.projection = nn.Sequential(
                nn.Linear(1280, 4), nn.Tanh()
            )
            self.quantum_layer = qml.qnn.TorchLayer(
                quantum_circuit,
                weight_shapes={"weights": (3, 4)}
            )
            self.classifier = nn.Sequential(
                nn.Linear(4, 16),
                nn.ReLU(),
                nn.Linear(16, 3)
            )

        def forward(self, images):
            features = self.backbone(images)
            quantum_inputs = self.projection(features)
            quantum_features = self.quantum_layer(quantum_inputs)
            return self.classifier(quantum_features)

    model = HybridModel()

    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "hybrid_federated_model.pth"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model.load_state_dict(torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    ))

    model.eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

st.title("🧠 NeuroQuantum AI")
st.caption("Hybrid Quantum Federated Learning | Brain MRI Research Prototype")
st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("MRI Image Upload")

    uploaded_file = st.file_uploader(
        "Upload a brain MRI image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(
            image,
            caption="Uploaded MRI Image",
            use_container_width=True
        )

        if st.button("Analyse MRI Image"):
            try:
                model = load_model()
                tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    logits = model(tensor)
                    probabilities = F.softmax(logits, dim=1)[0]

                names = ["Meningioma", "Glioma", "Pituitary"]
                index = int(probabilities.argmax().item())
                confidence = float(probabilities[index].item())

                st.session_state["result"] = {
                    "name": names[index],
                    "confidence": confidence,
                    "probabilities": probabilities.tolist()
                }

            except Exception as error:
                st.error(f"Prediction failed: {error}")

with right:
    st.subheader("AI Prediction Results")

    if "result" in st.session_state:
        result = st.session_state["result"]

        st.success(f"Predicted class: {result['name']}")
        st.metric(
            "Model confidence",
            f"{result['confidence']*100:.2f}%"
        )

        st.write("Class-wise probabilities")

        for name, probability in zip(
            ["Meningioma", "Glioma", "Pituitary"],
            result["probabilities"]
        ):
            st.write(f"**{name}** — {probability*100:.2f}%")
            st.progress(probability)

        st.warning(
            "This is a research prototype, not a medical diagnosis. "
            "Predictions must not be used for clinical decisions."
        )
    else:
        st.info(
            "Upload an MRI image and select Analyse MRI Image."
        )

st.divider()

st.caption(
    "Research prototype | EfficientNet-B0 + 4-qubit variational quantum circuit "
    "| Five simulated federated clients"
)


   
           
   
   
               
