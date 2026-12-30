"""Immutable EleutherAI/pythia-410m revisions. Digests refer to model.safetensors."""

from .laesion_scaling import MODELS

# Hugging Face /api/models/EleutherAI/pythia-410m/revision/stepN?blobs=true
CHECKPOINTS = {
    0: ["8bba10b3d3588a20deaaeacca9efc46a680ca91d",
          "25c40c86d28f75cad7f98fca8a4ed4a75485423f14df85832226b4ded66c097d"],
    16: ["b211529caceb00f3c7148a7c073993401f12db6e",
          "31c884563a9736e882ecab4a6341f41a4f5a7bb103a1172a2379a5bfe4f94a6d"],
    32: ["1ac6aa5faedc3c142cce97a2516f841d677fc199",
          "550fe8b59476590940ff1e99a1c1f74c0bcdc69df7968279c0fefec9dc960b7d"],
    64: ["3da88c26b003ce4b2511b9b0f0de5751dd9bfd36",
          "f25c9efc51994dd4e77209c375aa02e42837776cc2e2eb0008b3ee949cffe441"],
    128: ["15f95f56be4005f0380715a9e087d9782deb9861",
          "89997a8ffed3485ff0ea61b859eff8004da8ef930b094ec29ce09a829313bd43"],
    256: ["d578bb6ee435535f06872425332b77b2bbc7a81e",
          "f5f74a4b098f147c2d4cf0ee24d9377a7b988a637e147feb020e87508c6122f3"],
    512: ["c34decdeaf02e4b2afd98c6bfd9ab2b094964c27",
          "85ec96c39ebdd7b611fdaf3ba40ee07f6643ebea4ee576af1db42c06fa09ee68"],
    1000: ["1091939841611a37efe2bdfdf2bfd4f7778b0b0c",
          "6637e3a83ee3bb3f778c462daf3aa27435e8b12e4cb6ace631ddcb31e9110304"],
    2000: ["e7a3d8e06fe8cc3b169828c61bb8bc2bea4d705c",
          "be6bd059dc6baa25977b0cf724a040cf3d60c9c6c444323a6726693573806c12"],
    3000: ["944cc4753664e74a0ece48968636d9b2a173c0c3",
          "2ac65105f719273adc4d8ec91799b792879ba61bb2ea7cc01e20cba362306f77"],
    4000: MODELS["410m-step4000"],
    16000: MODELS["410m-step16000"],
    64000: MODELS["410m-step64000"],
    143000: ["bba6a464f54bbf08fc174cfb351d9794d58af21d",
          "1c88b0bf18293fae0e09c1d978b14b1adb08cb6a83154463133982fe460fcea4"],
}
