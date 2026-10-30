#include "RealFFT.h"
#include <kiss_fftr.h>
#include <cmath>
#include <complex>
#include <iostream>
#include <numbers>
#include <random>
#include <vector>
#include <cstdlib>

int main()
{
    try
    {
        std::mt19937 rng (65321);
        std::uniform_real_distribution<float> random (-1.f, 1.f);
        for (int n : { 960, 1024, 3072, 6144 })
        {
            dereverb::RealFFT f (n);
            dereverb::RealFFTDouble d (n);
            auto* kiss = kiss_fftr_alloc (n, 0, nullptr, nullptr);
            if (! kiss) throw std::bad_alloc();
            std::vector<float> x (n), back (n);
            std::vector<double> xd (n), backd (n);
            std::vector<dereverb::RealFFT::Complex> spectrum (n/2+1);
            std::vector<dereverb::RealFFTDouble::Complex> spectrumd (n/2+1);
            std::vector<kiss_fft_cpx> reference (n/2+1);
            // Impulse, DC, Nyquist and random inputs cover packing/sign/scaling.
            for (int test = 0; test < 4; ++test)
            {
                for (int i = 0; i < n; ++i)
                    xd[i] = x[i] = test == 0 ? (i == 3 ? 1.f : 0.f)
                        : test == 1 ? 1.f : test == 2 ? (i%2 ? -1.f : 1.f) : random (rng);
                f.forward (x.data(), spectrum.data());
                d.forward (xd.data(), spectrumd.data());
                kiss_fftr (kiss, x.data(), reference.data());
                double error = 0, power = 0;
                for (int k = 0; k <= n/2; ++k)
                {
                    error += std::pow (spectrum[k].r-reference[k].r, 2)+std::pow (spectrum[k].i-reference[k].i, 2);
                    power += std::pow (reference[k].r, 2)+std::pow (reference[k].i, 2);
                }
                if (std::sqrt (error/std::max (power, 1e-20)) > 2e-6) throw std::runtime_error ("Float FFT differs from KISS");
                // Check double forward independently against the DFT at selected bins.
                for (int k : { 0, 1, 13, n/4, n/2 })
                {
                    std::complex<double> expected {};
                    for (int j = 0; j < n; ++j)
                        expected += xd[j]*std::polar (1., -2.*std::numbers::pi*k*j/n);
                    if (std::abs (expected-std::complex<double> (spectrumd[k].r, spectrumd[k].i)) > 1e-8)
                        { std::cerr << "n=" << n << " test=" << test << " k=" << k << " expected=" << expected << " actual=" << spectrumd[k].r << "," << spectrumd[k].i << " error=" << std::abs (expected-std::complex<double> (spectrumd[k].r, spectrumd[k].i)) << "\n"; throw std::runtime_error ("Double FFT differs from DFT"); }
                }
                f.inverse (spectrum.data(), back.data());
                d.inverse (spectrumd.data(), backd.data());
                for (int i = 0; i < n; ++i)
                    if (std::abs (back[i]/n-x[i]) > 1e-6 || std::abs (backd[i]/n-xd[i]) > 1e-12)
                        throw std::runtime_error ("FFT roundtrip/scaling differs");
            }
            std::free (kiss);
            std::cout << "PFFFT float/double size " << n << " passed\n";
        }
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
