import torch
import torch.nn as nn
import torch.nn.functional as F


class Prompt(nn.Module):
    def __init__(self, prompt_alpha=0.01, volume_size=(128, 128, 128), batch_size=1):
        super().__init__()
        D_size, H_size, W_size = volume_size
        self.D_prompt_size = int(D_size * prompt_alpha) if int(D_size * prompt_alpha) > 1 else 1
        self.H_prompt_size = int(H_size * prompt_alpha) if int(H_size * prompt_alpha) > 1 else 1
        self.W_prompt_size = int(W_size * prompt_alpha) if int(W_size * prompt_alpha) > 1 else 1

        self.init_para = torch.ones((batch_size, 1, self.D_prompt_size, self.H_prompt_size, self.W_prompt_size))
        self.data_prompt = nn.Parameter(self.init_para, requires_grad=True)

    def update(self, init_data):
        with torch.no_grad():
            self.data_prompt.copy_(init_data)

    def iFFT(self, amp_src_, pha_src, imgD, imgH, imgW):
        # recompose fft
        real = torch.cos(pha_src) * amp_src_
        imag = torch.sin(pha_src) * amp_src_
        fft_src_ = torch.complex(real=real, imag=imag)

        src_in_trg = torch.fft.ifft2(fft_src_, dim=(-3, -2, -1), s=[imgD, imgH, imgW]).real
        return src_in_trg

    def forward(self, x):
        _, _, imgD, imgH, imgW = x.size()

        fft = torch.fft.fft2(x.clone(), dim=(-3, -2, -1))

        # extract amplitude and phase of both ffts
        amp_src, pha_src = torch.abs(fft), torch.angle(fft)
        amp_src = torch.fft.fftshift(amp_src)

        # obtain the low frequency amplitude part
        D_padding_size = (imgD - self.D_prompt_size) // 2
        H_padding_size = (imgH - self.H_prompt_size) // 2
        W_padding_size = (imgW - self.W_prompt_size) // 2

        prompt = F.pad(self.data_prompt, [W_padding_size, imgW - W_padding_size - self.W_prompt_size,
                                          H_padding_size, imgH - H_padding_size - self.H_prompt_size,
                                          D_padding_size, imgD - D_padding_size - self.D_prompt_size],
                       mode='constant', value=1.0).contiguous()
        print(D_padding_size, H_padding_size, W_padding_size, prompt.shape)
        amp_src_ = amp_src * prompt
        amp_src_ = torch.fft.ifftshift(amp_src_)

        amp_low_ = amp_src[:, :,
                           D_padding_size:D_padding_size + self.D_prompt_size,
                           H_padding_size:H_padding_size + self.H_prompt_size,
                           W_padding_size:W_padding_size + self.W_prompt_size]

        src_in_trg = self.iFFT(amp_src_, pha_src, imgD, imgH, imgW)
        return src_in_trg


if __name__ == "__main__":
    prompt = Prompt(prompt_alpha=0.1, volume_size=(64, 192, 192), batch_size=1)
    prompt.cuda().eval()
    input = torch.randn(2, 1, 64, 192, 112).cuda()
    print(input.mean(), input.std())
    prompt_input = prompt(input)
    # print(prompt.data_prompt.data.size(), prompt_input.size())
    print(prompt_input.mean(), prompt_input.std())
