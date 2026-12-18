#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "PluginProcessor.h"
#include <windows.h>
#include <iostream>
#include <stdexcept>

namespace
{
struct PaintProbe final : juce::Component
{
    int paintCount = 0;
    bool changed = false, paintedChanged = false;
    void paint (juce::Graphics& g) override
    {
        ++paintCount;
        paintedChanged = changed;
        g.fillAll (changed ? juce::Colours::green : juce::Colours::red);
    }
};
void pumpMessages (ULONGLONG milliseconds)
{
    const auto end = GetTickCount64() + milliseconds;
    while (GetTickCount64() < end)
    {
        MSG message;
        while (PeekMessageW (&message, nullptr, 0, 0, PM_REMOVE))
        {
            TranslateMessage (&message);
            DispatchMessageW (&message);
        }
        Sleep (5);
    }
}
}

int main (int argc, char** argv)
{
    std::cout << std::unitbuf;
    try
    {
        if (argc < 2 || argc > 3) throw std::runtime_error ("Expected screenshot PNG path [--hold]");
        {
            juce::ScopedJuceInitialiser_GUI gui;
            DeReverbProcessor processor;
            for (int cycle = 0; cycle < 3; ++cycle)
            {
                std::unique_ptr<juce::AudioProcessorEditor> editor (processor.createEditor());
                PaintProbe probe;
                probe.setBounds (620, 366, 8, 8);
                editor->addAndMakeVisible (probe);
                editor->setTopLeftPosition (40, 40);
                editor->addToDesktop (0);
                editor->setVisible (true);
                editor->toFront (true);
                pumpMessages (cycle == 0 ? 1500 : 100);
                if (cycle == 0)
                {
                    // CPU reference only. Capture the desktop separately to
                    // verify the visible native rendering backend.
                    const auto image = editor->createComponentSnapshot (
                        editor->getLocalBounds(), true, 1.0f, juce::SoftwareImageType());
                    auto stream = juce::File (juce::String (argv[1])).createOutputStream();
                    if (! stream) throw std::runtime_error ("Cannot open screenshot file");
                    stream->setPosition (0); stream->truncate();
                    if (! juce::PNGImageFormat().writeImageToStream (image, *stream))
                        throw std::runtime_error ("Cannot save screenshot");
                    const auto renderer = editor->getPeer()->getAvailableRenderingEngines()[editor->getPeer()->getCurrentRenderingEngine()];
                    juce::File (juce::String (argv[1])).withFileExtension (".txt").replaceWithText ("renderer=" + renderer + "\n");
                    std::cout << "Captured native editor; renderer=" << renderer << '\n';
                    if (argc == 3) pumpMessages (90000);
                }
                // A component snapshot calls paint directly, so take this
                // baseline after snapshots and require an actual native repaint.
                const auto paintsBefore = probe.paintCount;
                probe.changed = true;
                probe.repaint();
                for (auto* child : editor->getChildComponent (0)->getChildren())
                {
                    if (auto* slider = dynamic_cast<juce::Slider*> (child))
                        if (slider->getName() == "Clean Voice")
                            slider->setValue (-12.0, juce::sendNotificationSync);
                }
                pumpMessages (500);
                if (probe.paintCount <= paintsBefore || ! probe.paintedChanged)
                    throw std::runtime_error ("Native peer did not paint changed controls");
                std::cout << "PASS: native repaint after control change, cycle " << cycle << '\n';
                std::cout << "Closing editor cycle " << cycle << '\n';
                editor.reset();
                std::cout << "Editor closed cycle " << cycle << '\n';
            }
        }
        std::cout << "PASS: three native editor open/close cycles and full JUCE shutdown\n";
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
