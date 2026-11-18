#include "PluginProcessor.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
void require (bool ok, const char* reason) { if (! ok) throw std::runtime_error (reason); }
void set (DeReverbProcessor& p, const char* id, float value)
{
    auto* parameter = p.parameters.getParameter (id);
    parameter->setValueNotifyingHost (parameter->convertTo0to1 (value));
}
float get (DeReverbProcessor& p, const char* id) { return p.parameters.getRawParameterValue (id)->load(); }
void restore (DeReverbProcessor& processor, const juce::ValueTree& state)
{
    juce::MemoryBlock data;
    juce::AudioProcessor::copyXmlToBinary (*state.createXml(), data);
    processor.setStateInformation (data.getData(), static_cast<int> (data.getSize()));
}
}

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        DeReverbProcessor p;
        require (! p.levelMeters.isActive(), "Meter capture should default off without an editor");
        std::unique_ptr<juce::AudioProcessorEditor> editor (p.createEditor());
        require (p.levelMeters.isActive(), "Editor did not activate metering");
        require (editor->getWidth() == 640 && editor->getHeight() == 380, "Expected vertically compact editor");
        juce::Slider *clean = nullptr, *reverb = nullptr;
        juce::ToggleButton *cleanEnable = nullptr, *reverbEnable = nullptr;
        juce::ComboBox* model = nullptr;
        juce::Label *warningText = nullptr, *warningLamp = nullptr;
        juce::TextButton* safeMode = nullptr;
        juce::TextButton* gpuEnable = nullptr;
        int dials = 0, buttons = 0, combos = 0, meters = 0;
        for (auto* component : editor->getChildren())
        {
            if (component->getName() == "Processing overload warning") warningText = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Processing overload indicator") warningLamp = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "GPU acceleration") gpuEnable = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Safe mode") safeMode = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Input level" || component->getName() == "Clean level meter"
                || component->getName() == "Reverb level meter") ++meters;
            if (auto* slider = dynamic_cast<juce::Slider*> (component))
            {
                ++dials;
                if (slider->getName() == "Clean") clean = slider;
                if (slider->getName() == "Reverb") reverb = slider;
            }
            if (auto* button = dynamic_cast<juce::ToggleButton*> (component))
            {
                ++buttons;
                if (button->getName() == "Enable Clean") cleanEnable = button;
                if (button->getName() == "Enable Reverb") reverbEnable = button;
            }
            if (auto* combo = dynamic_cast<juce::ComboBox*> (component)) { ++combos; model = combo; }
        }
        require (dials == 2 && buttons == 2 && combos == 1 && clean && reverb && cleanEnable && reverbEnable && model,
                 "Editor must contain just two level dials, two Enable buttons and one selector");
        require (meters == 3, "Expected input, clean and removed-signal meters");
        require (gpuEnable && gpuEnable->isVisible() == p.hasGpuAcceleration(), "GPU button visibility disagrees with discovery");
        require (! gpuEnable->getToggleState() && ! p.isGpuRequested(), "Opening the editor activated GPU inference");
        require (p.parameters.getParameter("gpu") == nullptr, "GPU opt-in must not be restored or automated");
        require (safeMode && ! safeMode->getToggleState(), "Safe mode control must default off");
        safeMode->setToggleState (true, juce::sendNotificationSync);
        require (get (p, "safeMode") == 1.f, "Safe mode control did not reach its saved parameter");
        set (p, "safeMode", 0.f);
        require (! safeMode->getToggleState(), "Safe mode state did not update its control");
        require (warningText && warningLamp && ! warningText->isVisible() && ! warningLamp->isVisible(),
                 "Load warning should exist and be hidden before any missed deadlines");
        require (warningText->getText().contains ("Plugin cannot keep up") && warningText->getText().contains ("Possibly high CPU load"),
                 "Load warning must explain what happened and its possible cause");
        for (auto* slider : { clean, reverb })
        {
            require (slider->getSliderStyle() == juce::Slider::RotaryHorizontalVerticalDrag, "Expected rotary level dial");
            require (slider->getMinimum() == -60 && slider->getMaximum() == 6 && std::abs (slider->getValue()) < 1e-5, "Wrong dial range/default");
            require (std::abs (slider->valueToProportionOfLength (0) - 0.5) < 1e-9, "Unity must be halfway round dial");
            require (slider->proportionOfLengthToValue (0) == -60 && std::abs (slider->proportionOfLengthToValue (1) - 6) < 1e-9, "Wrong dial endpoints");
            require (std::abs (slider->proportionOfLengthToValue (0.25) + 6.020599913) < 1e-6, "Lower dial taper is not logarithmic in dB");
            require (slider->getDoubleClickReturnValue() == 0, "Double click must restore unity");
        }
        require (cleanEnable->getToggleState() && ! reverbEnable->getToggleState(), "Wrong default enabled stems");
        require (get (p, "cleanLevel") == 0 && get (p, "reverbLevel") == 0, "Enable flags must not be encoded as level changes");
        auto* level = p.parameters.getParameter ("cleanLevel");
        require (level->convertFrom0to1 (level->getValueForText (juce::String::fromUTF8 ("−∞"))) == -60,
                 "Infinity text must parse as mute");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        require (model->getSelectedId() == 2 && get (p, "mode") == 1.f, "Editor must initially select Fast");
        require(model->getNumItems()==2 && model->getItemText(0)=="Model A (Fast)" && model->getItemText(1)=="Model B (Quality)","Current model labels/order changed");
        model->setSelectedId(2,juce::sendNotificationSync);
        require(get(p,"mode")==1 && p.parameters.getParameter("mode")->getValue()==1.f,"Model A endpoint changed");
        model->setSelectedId(1,juce::sendNotificationSync);
        require(get(p,"mode")==0,"Model B endpoint changed");
        p.parameters.getParameter("mode")->setValueNotifyingHost(1.f);
        require(model->getSelectedId()==2,"Model A automation did not update editor");
#else
        model->setSelectedId(2,juce::sendNotificationSync);
        require(get(p,"mode")==1,"Model A selection failed");
#endif
        reverb->setValue (-9, juce::sendNotificationSync);
        reverbEnable->setToggleState (true, juce::sendNotificationSync);
        cleanEnable->setToggleState (false, juce::sendNotificationSync);
        require (get (p, "cleanEnabled") == 0 && get (p, "reverbEnabled") == 1, "Enable controls did not reach processor");
        require (get (p, "reverbLevel") == -9, "Enabling a stem changed its level");
        set (p, "reverbEnabled", 0);
        require (! reverbEnable->getToggleState() && get (p, "reverbLevel") == -9, "Host mute automation must preserve level");
        set (p, "cleanEnabled", 1);
        set (p, "reverbLevel", 0);
        require (std::abs (reverb->getValue()) < 1e-5 && cleanEnable->getToggleState(), "Host controls did not update editor");
        juce::MemoryBlock saved;
        p.getStateInformation (saved);
        DeReverbProcessor resumed;
        resumed.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
        require (get (resumed, "mode") == get(p,"mode") && get (resumed, "cleanEnabled") == 1 && get (resumed, "reverbEnabled") == 0
                 && get (resumed, "cleanLevel") == 0 && get (resumed, "reverbLevel") == 0, "New controls did not round-trip");
        auto legacy = p.parameters.copyState();
        for (const auto* id : { "cleanEnabled", "reverbEnabled" }) legacy.removeChild (legacy.getChildWithProperty ("id", id), nullptr);
        legacy.getChildWithProperty ("id", "cleanLevel").setProperty ("value", -60.f, nullptr);
        legacy.getChildWithProperty ("id", "reverbLevel").setProperty ("value", 0.f, nullptr);
        legacy.getChildWithProperty ("id", "mode").setProperty ("value", 0.f, nullptr);
        restore (resumed, legacy);
        require (get (resumed, "cleanEnabled") == 0 && get (resumed, "reverbEnabled") == 1
                 && get (resumed, "cleanLevel") == 0 && get (resumed, "reverbLevel") == 0 && get (resumed, "mode") == 0,
                 "Legacy delta-only state must migrate without reconstructing dry audio or changing the selected model");
        if (argc > 1)
        {
            // Illustrative meter readings for visual QA, not a model render.
            p.levelMeters.publish ({ 0.25f, 0.15f, 0.065f });
            juce::Thread::sleep (45);
            juce::Timer::callPendingTimersSynchronously();
            const auto image = editor->createComponentSnapshot (editor->getLocalBounds(), true, 2.0f);
            const juce::File file { juce::String (argv[1]) };
            auto stream = file.createOutputStream();
            require (stream != nullptr, "Cannot create preview");
            stream->setPosition (0); stream->truncate();
            require (juce::PNGImageFormat().writeImageToStream (image, *stream), "Cannot encode preview");
        }
        editor.reset();
        require (! p.levelMeters.isActive(), "Editor left metering active after close");
        std::cout << "PASS: minimal GUI, logarithmic dial taper/unity midpoint, A/B mapping, enable automation and state migration\n";
    }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
