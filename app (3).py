
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
from torchvision import models, transforms
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="NeuroQuantum AI",
    page_icon="🧠",
    layout="wide"
)

# Professional UI styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #08111f, #101e33);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stMetric"] {
    background: #17243a;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263b58;
}
.stButton button {
    background: #2563eb;
    color: white;
    border-radius: 10px;
    width: 100%;
    height: 48px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# Load trained hybrid quantum model
@st.cache_resource
def load_model():

    n_qubits = 4
    qdev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(
        qdev,
        interface="torch",
        diff_method="backprop"
    )
    def quantum_circuit(inputs, weights):

        qml.AngleEmbedding(
            inputs,
            wires=range(n_qubits),
            rotation="Y"
        )

        qml.BasicEntanglerLayers(
            weights,
            wires=range(n_qubits)
        )

        return [
            qml.expval(qml.PauliZ(i))
            for i in range(n_qubits)
        ]

    class HybridModel(nn.Module):

        def __init__(self):
            super().__init__()

            self.backbone = models.efficientnet_b0(
                weights=None
            )

            self.backbone.classifier = nn.Identity()

            self.projection = nn.Sequential(
                nn.Linear(1280, 4),
                nn.Tanh()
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

            quantum_features = self.quantum_layer(
                quantum_inputs
            )

            return self.classifier(quantum_features)

    model = HybridModel()

    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "hybrid_federated_model.pth"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "hybrid_federated_model.pth not found."
        )

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# Application header
st.title("🧠 NeuroQuantum AI")

st.markdown(
    "### Hybrid Quantum Federated Learning for Brain MRI Classification"
)

st.caption(
    "EfficientNet-B0 | 4-Qubit Variational Quantum Circuit | "
    "Five Simulated Federated Clients"
)

st.divider()


# Main layout
left, right = st.columns([1, 1], gap="large")

with left:

    st.subheader("📤 MRI Image Upload")

    uploaded_file = st.file_uploader(
        "Choose a Brain MRI Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Brain MRI",
            use_container_width=True
        )

        if st.button(
            "🔍 Analyse MRI Image",
            use_container_width=True
        ):

            try:

                with st.spinner("Analysing MRI image..."):

                    model = load_model()

                    tensor = transform(image).unsqueeze(0)

                    with torch.inference_mode():

                        logits = model(tensor)

                        probabilities = F.softmax(
                            logits,
                            dim=1
                        )[0]

                    names = [
                        "Meningioma",
                        "Glioma",
                        "Pituitary"
                    ]

                    index = int(
                        probabilities.argmax().item()
                    )

                    confidence = float(
                        probabilities[index].item()
                    )

                    st.session_state["result"] = {
                        "name": names[index],
                        "confidence": confidence,
                        "probabilities": probabilities.tolist()
                    }

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


with right:

    st.subheader("🧬 AI Prediction Results")

    if "result" in st.session_state:

        result = st.session_state["result"]

        # Main predicted class
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #123c55, #17243a);
                padding: 25px;
                border-radius: 15px;
                border: 1px solid #38bdf8;
                text-align: center;
                margin-bottom: 20px;
            ">
                <p style="
                    font-size: 15px;
                    color: #bae6fd;
                    margin-bottom: 8px;
                ">
                    FINAL PREDICTED CLASS
                </p>

                <h1 style="
                    color: white;
                    font-size: 34px;
                    margin: 5px;
                ">
                    {result['name']}
                </h1>

                <p style="
                    font-size: 21px;
                    color: white;
                    margin-top: 12px;
                ">
                    Confidence: {result['confidence']*100:.2f}%
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Class-wise probabilities
        st.markdown("### Class-wise Probability Distribution")

        names = [
            "Meningioma",
            "Glioma",
            "Pituitary"
        ]

        for name, probability in zip(
            names,
            result["probabilities"]
        ):

            st.write(
                f"**{name}** — {probability*100:.2f}%"
            )

            st.progress(probability)

        # Uncertainty information
        if result["confidence"] < 0.50:

            st.warning(
                "Low model confidence: the predicted class "
                "has limited separation from the other classes. "
                "This result requires further review."
            )

        elif result["confidence"] < 0.75:

            st.info(
                "Moderate model confidence. "
                "Further review is recommended."
            )

        else:

            st.success(
                "The model assigns a higher probability "
                "to the predicted class."
            )

        st.warning(
            "Research prototype only. Not intended for "
            "clinical diagnosis or treatment decisions."
        )

    else:

        st.info(
            "Upload an MRI image and click Analyse MRI Image "
            "to view the predicted tumor class."
        )


st.divider()

# Footer
st.caption(
    "NeuroQuantum AI | Research Prototype | "
    "Hybrid Quantum Federated Brain MRI Classification"
)
