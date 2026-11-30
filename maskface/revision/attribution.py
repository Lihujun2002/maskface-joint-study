"""Source attribution for this experiment; this module changes no model behavior.

Third-party implementations are imported, not presented as project inventions:
* revision/models.py: torchvision.models.resnet18, torchvision BSD license.
  https://github.com/pytorch/vision (license copy in docs/third_party_licenses/).
* revision/data.py, real_data.py and demo.py: facenet_pytorch.MTCNN, MIT license.
  https://github.com/timesler/facenet-pytorch (license copy in the same folder).
* revision/geometry.py: PNG assets from MaskTheFace, MIT license, source commit
  caf4d6ca2328f6f97c5f1947db4f03b3197fb62a. The area-control pipeline is separate.

Method references for the repository's formula implementations:
CBAM: Woo et al., DOI 10.1007/978-3-030-01234-2_1, channel then spatial sigmoid.
ArcFace: Deng et al., DOI 10.1109/CVPR.2019.00482, angular-margin identity loss.
U-Net: Ronneberger et al., DOI 10.1007/978-3-319-24574-4_28, skip architecture.
SSIM: Wang et al., DOI 10.1109/TIP.2003.819861, structural similarity formula.

The VGGFace2 InceptionResnetV1 is confined to the separately identified public
baseline/diagnostics; it is not the identity backbone of the ResNet18 study.
See docs/A07第三方来源与复用说明.md for data, weight and asset provenance.
"""
