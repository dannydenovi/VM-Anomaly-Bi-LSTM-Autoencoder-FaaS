import torch
import torch.nn as nn


class GlobalAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super(GlobalAutoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(64, latent_dim),   # bottleneck
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),

            nn.Linear(32, 8),   # bottleneck
            nn.LeakyReLU(0.2)
        )

        # Decoder (simmetrico)
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),

            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class LSTMAutoencoder(nn.Module):
    def __init__(self, num_features, hidden_size=32, latent_size=16, num_layers=1):
        super(LSTMAutoencoder, self).__init__()
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_layers = num_layers

        # Encoder LSTM
        self.encoder_lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.encoder_fc = nn.Linear(hidden_size, latent_size)

        # Decoder LSTM
        self.decoder_fc = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=num_features,
            num_layers=num_layers,
            batch_first=True
        )

    def forward(self, x):
        # x: (batch, seq_len, num_features)
        _, (h, _) = self.encoder_lstm(x)         # h: (num_layers, batch, hidden_size)
        z = self.encoder_fc(h[-1])               # bottleneck (batch, latent_size)

        # ripeti per ogni timestep
        decoder_input = self.decoder_fc(z).unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder_lstm(decoder_input)
        return out  # shape (batch, seq_len, num_features)
    

class GlobalLSTMAutoencoder(nn.Module):
    def __init__(self, num_features, hidden_size=64, latent_size=32, num_layers=2):
        super(GlobalLSTMAutoencoder, self).__init__()
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_layers = num_layers

        # Encoder LSTM bidirezionale
        self.encoder_lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.encoder_fc = nn.Linear(hidden_size * 2, latent_size)

        # Decoder LSTM
        self.decoder_fc = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=num_features,
            num_layers=num_layers,
            batch_first=True
        )

    def forward(self, x):
        # Encoder
        _, (h, _) = self.encoder_lstm(x)   # h: (num_layers*2, batch, hidden_size)
        h_cat = torch.cat([h[-2], h[-1]], dim=-1)  # concat direzioni
        z = self.encoder_fc(h_cat)         # (batch, latent_size)

        # Decoder
        decoder_input = self.decoder_fc(z).unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder_lstm(decoder_input)
        return out  # (batch, seq_len, num_features)