import torch

from torch import nn
from torchvision.models import resnet
from torchvision.transforms import Normalize

from .positional_encoding import PositionalEncoding2D

'''
LSTR:
Model from End-to-end Lane Shape Prediction with Transformers
https://arxiv.org/pdf/2011.04233.pdf
'''
class LSTR(nn.Module):

    def __init__(self, num_lanes=7, backbone_pretrained=True,

                 encoder_dim=256, encoder_num_head=8,
                 encoder_ffdim=1024, encoder_dropout=0.1,

                 decoder_dim=256, decoder_num_head=8,
                 decoder_ffdim=1024, decoder_dropout=0.1):

        super().__init__()

        # resnet50 backbone
        base = resnet.resnet50(pretrained=backbone_pretrained)
        base_ff = nn.Conv2d(1024, encoder_dim, 1)

        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base_ff
        )

        self.normalize  = Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

        # 2D positional embedding
        self.pos_enc = PositionalEncoding2D(encoder_dim)

        # Encoder
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(encoder_dim, encoder_num_head,
                                       encoder_ffdim, encoder_dropout),
            num_layers=3
        )

        # Decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(decoder_dim, decoder_num_head,
                                       decoder_ffdim, decoder_dropout),
            num_layers=3
        )

        # Decoder Tokens
        decoder_tokens = torch.zeros(num_lanes, decoder_dim)
        self.register_parameter("lane_tokens", nn.Parameter(decoder_tokens))

        # Classifier
        # NOTE: A little different from the paper
        # emb -> [k'', m'', n', b'', f'', start_y, end_y, confidence]
        self.classifier = nn.Sequential(
            nn.Linear(decoder_dim, decoder_dim),
            nn.ReLU(),
            nn.Linear(decoder_dim, decoder_dim),
            nn.ReLU(),
            nn.Linear(decoder_dim, 8)
        )

    def forward(self, x):

        x = self.normalize(x)
        x = self.backbone(x)
        x = self.pos_enc(x)

        # reshape to a sequence
        b, c, h, w = x.shape
        x = x.view(b, c, -1)
        x = x.permute(2, 0, 1)

        x = self.encoder(x)

        lane_tokens = self.lane_tokens.unsqueeze(1).expand(-1, b, -1)
        x = self.decoder(lane_tokens, x)

        x = self.classifier(x)

        # limit start_y, end_y between [0, 1]
        # confidence use BCE with logits, so no need for sigmoid here
        x[:, :, -3:-1] = torch.sigmoid(x[:, :, -3:-1])

        return x
