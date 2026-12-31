#include "SpectrumPanel.h"
#include "SignalColours.h"
#include "PluginProcessor.h"

#include <cmath>
#include <cstdlib>
#include <numbers>
#include <optional>

namespace
{
namespace palette = dereverb::signalColours;
const auto text = juce::Colours::white;
using palette::muted;
const auto& border = palette::grid;
const auto& strengthColour = palette::spectral;
const auto handleFill = juce::Colour (0xff331d48);
constexpr std::array<const char*, 5> parameterIds { "bandLow", "bandMid", "bandHigh", "bandLowHz", "bandHighHz" };
constexpr std::array<const char*, 3> bandNames { "Low", "Mid", "High" };

float value (const juce::RangedAudioParameter& parameter)
{
    return parameter.convertFrom0to1 (parameter.getValue());
}

void setValue (juce::RangedAudioParameter& parameter, float normalized)
{
    parameter.beginChangeGesture();
    parameter.setValueNotifyingHost (normalized);
    parameter.endChangeGesture();
}

std::optional<float> numericValue (const juce::String& value)
{
    const auto entered = value.trim();
    const auto* start = entered.toRawUTF8();
    char* end = nullptr;
    const auto number = std::strtof (start, &end);
    if (end != start && *end == '\0' && std::isfinite (number)) return number;
    return std::nullopt;
}

juce::String frequencyText (float frequency)
{
    return juce::String (juce::roundToInt (frequency)) + " Hz";
}
}

SpectrumPanel::SpectrumPanel (DeReverbProcessor& p) : processor (p)
{
    setName ("Per-band strength");
    inputDb.fill (floorDb);
    outputDb.fill (floorDb);
    for (std::size_t n = 0; n < window.size(); ++n)
    {
        window[n] = 0.5f - 0.5f * std::cos (2.0f * std::numbers::pi_v<float>
                                            * static_cast<float> (n) / static_cast<float> (window.size()));
        windowSum += window[n];
    }

    for (std::size_t i = 0; i < parameters.size(); ++i)
        parameters[i] = processor.parameters.getParameter (parameterIds[i]);

    valueEntry.setInputRestrictions (14, "0123456789.");
    valueEntry.setJustification (juce::Justification::centred);
    valueEntry.setColour (juce::TextEditor::backgroundColourId, handleFill);
    valueEntry.setColour (juce::TextEditor::textColourId, text);
    valueEntry.onReturnKey = [this] { closeEntry (true); };
    valueEntry.onEscapeKey = [this] { closeEntry (false); };
    valueEntry.onFocusLost = [this] { closeEntry (true); };
    addChildComponent (valueEntry);

    constexpr std::array<const char*, 2> crossoverNames { "Low/Mid", "Mid/High" };
    for (std::size_t i = 0; i < crossoverFields.size(); ++i)
    {
        auto& label = crossoverLabels[i];
        auto& field = crossoverFields[i];
        auto& parameter = *parameters[bandCount + i];
        label.setText (crossoverNames[i], juce::dontSendNotification);
        label.setColour (juce::Label::textColourId, muted);
        label.setFont (juce::FontOptions { 15.0f });
        field.setName (juce::String (crossoverNames[i]) + " crossover");
        field.setTooltip ("Click to enter the crossover frequency in Hz.");
        field.setFont (juce::FontOptions { 16.0f });
        field.setJustificationType (juce::Justification::centred);
        field.setEditable (true, true);
        field.setColour (juce::Label::textColourId, text);
        field.setColour (juce::Label::backgroundColourId, palette::plotBackground);
        field.setColour (juce::Label::outlineColourId, palette::grid);
        field.setColour (juce::Label::outlineWhenEditingColourId, palette::violet);
        field.setColour (juce::TextEditor::textColourId, text);
        field.setColour (juce::TextEditor::backgroundColourId, handleFill);
        crossoverAttachments[i] = std::make_unique<juce::ParameterAttachment> (parameter, [&field] (float frequency)
        {
            field.setText (frequencyText (frequency), juce::dontSendNotification);
        });
        field.onTextChange = [this, i, &field, &parameter]
        {
            const auto entered = field.getText().trim();
            const auto digits = entered.endsWithIgnoreCase ("Hz") ? entered.dropLastCharacters (2) : entered;
            if (const auto frequency = numericValue (digits))
            {
                dereverb::EditorHistory::Edit edit (processor.editorHistory, parameter);
                crossoverAttachments[i]->setValueAsCompleteGesture (*frequency);
            }
            field.setText (frequencyText (value (parameter)), juce::dontSendNotification);
        };
        crossoverAttachments[i]->sendInitialUpdate();
        addAndMakeVisible (label);
        addAndMakeVisible (field);
    }

    reset.setTooltip ("Restore all bands to 100% and crossovers to 350 Hz and 3 kHz. Bands shape the whole chain.");
    reset.setMouseClickGrabsKeyboardFocus (false);
    reset.onClick = [this]
    {
        closeEntry (false);
        dereverb::EditorHistory::Edit edit (processor.editorHistory, "Reset bands");
        for (auto* parameter : parameters)
        {
            edit.watch (*parameter);
            setValue (*parameter, parameter->getDefaultValue());
        }
        repaint();
    };
    addAndMakeVisible (reset);
}

SpectrumPanel::~SpectrumPanel()
{
    valueEntry.onFocusLost = nullptr;
    if (dragging >= 0) parameters[static_cast<std::size_t> (dragging)]->endChangeGesture();
}

float SpectrumPanel::lastHz() const noexcept
{
    return std::min (20000.0f, static_cast<float> (frame.sampleRate * 0.5));
}

juce::Rectangle<float> SpectrumPanel::plot() const
{
    return getLocalBounds().toFloat().withTrimmedTop (62).withTrimmedBottom (94)
        .withTrimmedLeft (43).withTrimmedRight (50);
}

// Log frequency mapping, dB grid and trace construction adapted from
// SmartDucking's SpectrumPanel (RusAD32/SmartDucking, d258872f).
float SpectrumPanel::frequencyToX (float frequency, juce::Rectangle<float> bounds) const noexcept
{
    const auto normal = std::log (juce::jlimit (firstHz, lastHz(), frequency) / firstHz)
                      / std::log (lastHz() / firstHz);
    return bounds.getX() + normal * bounds.getWidth();
}

float SpectrumPanel::dbToY (float value, juce::Rectangle<float> bounds) const noexcept
{
    return juce::jmap (juce::jlimit (floorDb, 6.0f, value), floorDb, 6.0f,
                      bounds.getBottom() - 2.0f, bounds.getY() + 2.0f);
}

juce::Path SpectrumPanel::makeSpectrumPath (const Trace& values, juce::Rectangle<float> bounds) const
{
    juce::Path path;
    path.preallocateSpace (bins * 3);
    for (int bin = 0; bin < bins; ++bin)
    {
        // A flat run below the display floor needs only its two endpoints.
        const auto i = static_cast<std::size_t> (bin);
        if (i > 0 && i + 1 < values.size() && values[i - 1] <= floorDb
            && values[i] <= floorDb && values[i + 1] <= floorDb) continue;
        const auto normal = static_cast<float> (bin) / static_cast<float> (bins - 1);
        const auto x = bounds.getX() + normal * bounds.getWidth();
        const auto y = dbToY (values[i], bounds);
        if (bin == 0) path.startNewSubPath (x, y);
        else path.lineTo (x, y);
    }
    return path;
}

// Both traces use the same logarithmic mapping until the host rate changes.
void SpectrumPanel::prepareBins()
{
    mappedRate = frame.sampleRate;
    inputDb.fill (floorDb);
    outputDb.fill (floorDb);
    const auto multiplier = static_cast<float> (window.size() / frame.sampleRate);
    const auto spread = std::log (lastHz() / firstHz) / static_cast<float> (bins - 1);
    const auto powerEnd = static_cast<int> (power.size()) - 1;
    // Adjacent display bins share a geometric boundary. At high frequencies
    // each covers many FFT lines, including those below its centre.
    int first = std::max (0, int (std::ceil (firstHz * multiplier * std::exp (-0.5f * spread))));
    for (std::size_t i = 0; i < binMap.size(); ++i)
    {
        const auto at = static_cast<float> (i);
        const auto frequency = firstHz * std::exp (at * spread);
        const auto centre = std::clamp (frequency * multiplier, 0.0f, static_cast<float> (powerEnd));
        const auto lo = static_cast<int> (centre);
        const auto hi = std::min (powerEnd, lo + 1);
        const auto next = i + 1 == binMap.size() ? std::min (powerEnd, int (lastHz() * multiplier)) + 1
            : int (std::ceil (firstHz * std::exp ((at + 0.5f) * spread) * multiplier));
        binMap[i] = { lo, hi, first, std::min (powerEnd, next - 1), centre - static_cast<float> (lo) };
        first = next;
    }
}

void SpectrumPanel::updateTrace (Trace& trace, int lane)
{
    power.fill (0.0f);
    const auto norm = 4.0f / (windowSum * windowSum * static_cast<float> (frame.channels));
    for (int channel = 0; channel < frame.channels; ++channel)
    {
        const auto& samples = frame.lanes[static_cast<std::size_t> (channel * 2 + lane)];
        for (std::size_t i = 0; i < window.size(); ++i) scratch[i] = samples[i] * window[i];
        fft.forward (scratch.data(), transformed.data());
        for (std::size_t i = 0; i < power.size(); ++i)
        {
            const auto [re, im] = transformed[i];
            power[i] += (re * re + im * im) * norm;
        }
    }

    for (std::size_t i = 0; i < trace.size(); ++i)
    {
        const auto& bin = binMap[i];
        auto p = std::lerp (power[static_cast<std::size_t> (bin.lower)], power[static_cast<std::size_t> (bin.upper)], bin.fraction);
        for (int k = bin.first; k <= bin.last; ++k)
            p = std::max (p, power[static_cast<std::size_t> (k)]);
        const auto db = juce::jmax (floorDb, 10.0f * std::log10 (juce::jmax (p, 1e-12f)));
        trace[i] += (db > trace[i] ? 0.65f : 0.26f) * (db - trace[i]);
    }
}

void SpectrumPanel::visibilityChanged()
{
    if (isVisible()) return;
    inputDb.fill (floorDb);
    outputDb.fill (floorDb);
}

void SpectrumPanel::updateSpectrum()
{
    // Parameter automation must still redraw the handles without input.
    bool controlsChanged = false;
    for (std::size_t i = 0; i < parameters.size(); ++i)
    {
        const auto v = parameters[i]->getValue();
        controlsChanged |= std::abs (v - displayedValues[i]) > 0.f;
        displayedValues[i] = v;
    }
    const auto now = juce::Time::getMillisecondCounterHiRes();
    const auto fresh = processor.spectrum.take (frame) && frame.channels > 0;
    const auto rateChanged = fresh && std::abs (mappedRate - frame.sampleRate) > 0.0;
    if (rateChanged) prepareBins();
    float redrawPeak = floorDb;
    bool changed = false;
    // A complete 4096-sample frame takes 256 ms at 16 kHz. Decaying
    // mid-frame makes steady signals pulse at low host sample rates.
    const auto staleMs = std::max (150.0, 1000.0 * dereverb::SpectrumFeed::fftSize / frame.sampleRate + 65.0);
    if (fresh || now - lastFrame > staleMs)
    {
        for (int lane = 0; lane < 2; ++lane)
        {
            auto& trace = lane == 0 ? inputDb : outputDb;
            const auto previous = trace;
            if (fresh) updateTrace (trace, lane);
            else for (auto& db : trace) db += 0.25f * (floorDb - db);
            for (std::size_t i = 0; i < trace.size(); ++i)
            {
                if (trace[i] < floorDb + 0.01f) trace[i] = floorDb;
                changed |= std::abs (trace[i] - previous[i]) > 0.f;
                redrawPeak = std::max ({ redrawPeak, previous[i], trace[i] });
            }
        }
        if (fresh) lastFrame = now;
    }
    if (controlsChanged || rateChanged) repaint();
    else if (changed)
    {
        // Cover both the old and new curves, including stroke joins. Keep
        // controls above the signal out of routine spectrum repaints.
        const auto bounds = plot();
        repaint (bounds.withTop (dbToY (redrawPeak, bounds)).getSmallestIntegerContainer().expanded (5));
    }
}

SpectrumPanel::BandEdges SpectrumPanel::bandEdges (juce::Rectangle<float> bounds) const
{
    BandEdges edges { bounds.getX(), 0.0f, 0.0f, bounds.getRight() };
    for (int i = 0; i < crossoverCount; ++i)
    {
        const auto frequency = value (*parameters[static_cast<std::size_t> (bandCount + i)]);
        edges[static_cast<std::size_t> (i + 1)] =
            frequencyToX (std::min (frequency, static_cast<float> (frame.sampleRate * 0.45)), bounds);
    }
    return edges;
}

juce::Rectangle<float> SpectrumPanel::strengthRange (juce::Rectangle<float> bounds) const
{
    return bounds.reduced (0.0f, 14.0f);
}

float SpectrumPanel::strengthY (int band, juce::Rectangle<float> bounds) const
{
    const auto range = strengthRange (bounds);
    return range.getBottom() - range.getHeight() * parameters[static_cast<std::size_t> (band)]->getValue();
}

int SpectrumPanel::handleAt (juce::Point<float> point) const
{
    const auto bounds = plot();
    if (! bounds.expanded (6.0f, 2.0f).contains (point)) return -1;

    const auto edges = bandEdges (bounds);
    for (int band = 0; band < bandCount; ++band)
    {
        const auto index = static_cast<std::size_t> (band);
        if (point.x >= edges[index] && point.x < edges[index + 1]
            && std::abs (point.y - strengthY (band, bounds)) <= 9.0f)
            return band;
    }

    auto distance = 7.0f;
    auto handle = -1;
    for (int i = 0; i < crossoverCount; ++i)
    {
        const auto dx = std::abs (point.x - edges[static_cast<std::size_t> (i + 1)]);
        if (dx >= distance) continue;
        distance = dx;
        handle = bandCount + i;
    }
    return handle;
}

void SpectrumPanel::setHovered (int handle)
{
    hovered = handle;
    setMouseCursor (handle < 0 ? juce::MouseCursor::NormalCursor
                    : handle < bandCount ? juce::MouseCursor::UpDownResizeCursor
                                         : juce::MouseCursor::LeftRightResizeCursor);
    repaint();
}

void SpectrumPanel::paint (juce::Graphics& g)
{
    if (g.clipRegionIntersects ({ 0, 0, 1, getHeight() }))
    {
        g.setColour (border);
        g.drawVerticalLine (0, 0.0f, static_cast<float> (getHeight()));
    }
    if (g.clipRegionIntersects ({ 0, 0, getWidth(), 58 }))
    {
        g.setColour (text);
        g.setFont (juce::FontOptions { 17.0f, juce::Font::bold });
        g.drawText ("Per-band strength", 16, 11, 172, 26, juce::Justification::centredLeft);
        const bool adjusted = value (*parameters[0]) < 100 || value (*parameters[1]) < 100 || value (*parameters[2]) < 100;
        g.setColour (adjusted ? strengthColour : muted);
        g.setFont (juce::FontOptions { 15.0f });
        g.drawText (adjusted ? "Active" : "Flat", 188, 12, 72, 24, juce::Justification::centredLeft);
        palette::drawLegend (g, 43, 36);
    }
    g.setFont (juce::FontOptions { 14.0f });
    const auto bounds = plot();
    g.setColour (palette::plotBackground);
    g.fillRect (bounds);
    for (const auto db : { 0, -12, -24, -36, -48, -60, -72 })
    {
        const auto y = dbToY (static_cast<float> (db), bounds);
        g.setColour (border);
        g.drawHorizontalLine (juce::roundToInt (y), bounds.getX(), bounds.getRight());
        if (! g.clipRegionIntersects ({ 0, 0, 36, getHeight() })) continue;
        g.setColour (muted);
        g.drawText (juce::String (db), juce::Rectangle<int> (6, juce::roundToInt (y) - 8, 30, 16),
                    juce::Justification::centredRight);
    }
    for (const auto hz : { 50.0f, 100.0f, 300.0f, 1000.0f, 3000.0f, 10000.0f })
    {
        if (hz >= lastHz()) continue;
        const auto x = frequencyToX (hz, bounds);
        g.setColour (border);
        g.drawVerticalLine (juce::roundToInt (x), bounds.getY(), bounds.getBottom());
        if (! g.clipRegionIntersects ({ 0, juce::roundToInt (bounds.getBottom()) + 3, getWidth(), 16 })) continue;
        g.setColour (muted);
        const auto label = hz >= 1000 ? juce::String (hz / 1000.0f, 0) + "k" : juce::String (hz, 0);
        g.drawText (label, juce::Rectangle<int> (juce::roundToInt (x) - 17, juce::roundToInt (bounds.getBottom()) + 3, 34, 16),
                    juce::Justification::centred);
    }
    const auto inputPath = makeSpectrumPath (inputDb, bounds);
    auto inputArea = inputPath;
    inputArea.lineTo (bounds.getRight(), dbToY (floorDb, bounds));
    inputArea.lineTo (bounds.getX(), dbToY (floorDb, bounds));
    inputArea.closeSubPath();
    g.setColour (palette::inputFill);
    g.fillPath (inputArea);
    g.setColour (palette::original);
    g.strokePath (inputPath, juce::PathStrokeType (1.2f));
    g.setColour (palette::processed);
    g.strokePath (makeSpectrumPath (outputDb, bounds), juce::PathStrokeType (1.5f));

    g.setFont (juce::FontOptions { 14.0f, juce::Font::bold });
    const auto edges = bandEdges (bounds);
    for (int i = 0; i < crossoverCount; ++i)
    {
        const auto index = static_cast<std::size_t> (i);
        const auto handle = bandCount + i;
        const auto x = edges[index + 1];
        const auto active = handle == dragging || handle == hovered || handle == editing;
        g.setColour (palette::violet.withAlpha (active ? 1.0f : 0.78f));
        g.fillRect (x - (active ? 1.0f : 0.5f), bounds.getY(), active ? 2.0f : 1.0f, bounds.getHeight());
        g.fillEllipse (x - 3.5f, bounds.getY() + 1.0f, 7.0f, 7.0f);

    }

    for (int i = 0; i < bandCount; ++i)
    {
        const auto index = static_cast<std::size_t> (i);
        const auto y = strengthY (i, bounds);
        const auto active = i == dragging || i == hovered || i == editing;
        const auto width = edges[index + 1] - edges[index];
        const auto centre = edges[index] + 0.5f * width;
        if (active)
        {
            g.setColour (strengthColour.withAlpha (0.10f));
            g.fillRect (edges[index], bounds.getY(), width, bounds.getHeight());
        }
        if (! g.clipRegionIntersects ({ 0, juce::roundToInt (y) - 14, getWidth(), 28 })) continue;
        g.setColour (strengthColour.withAlpha (active ? 1.0f : 0.88f));
        const auto thickness = active ? 2.5f : 1.5f;
        g.fillRect (edges[index], y - thickness * 0.5f, width, thickness);
        if (width < 42.0f)
        {
            g.fillEllipse (centre - 3.0f, y - 3.0f, 6.0f, 6.0f);
            continue;
        }

        const auto amount = value (*parameters[index]);
        const auto percent = juce::String (amount, juce::roundToInt (amount * 10.0f) % 10 == 0 ? 0 : 1) + "%";
        const auto label = width >= 91.0f ? juce::String (bandNames[index]) + "  " + percent : percent;
        const auto badge = juce::Rectangle<float> (std::min (width - 6.0f, 96.0f), 23.0f).withCentre ({ centre, y });
        g.setColour (handleFill);
        g.fillRoundedRectangle (badge, 3.0f);
        g.setColour (strengthColour.withAlpha (active ? 1.0f : 0.35f));
        g.drawRoundedRectangle (badge, 4.0f, 1.0f);
        g.setColour (active ? text : strengthColour);
        g.drawFittedText (label, badge.toNearestInt().reduced (2, 0), juce::Justification::centred, 1);
    }

    g.setFont (juce::FontOptions { 14.0f });
    g.setColour (strengthColour);
    const auto range = strengthRange (bounds);
    for (const auto percent : { 0, 50, 100 })
    {
        const auto y = range.getBottom() - range.getHeight() * static_cast<float> (percent) * 0.01f;
        g.drawText (juce::String (percent) + "%", juce::Rectangle<float> (bounds.getRight() + 7.0f, y - 8.0f, 40.0f, 16.0f),
                    juce::Justification::centredLeft);
    }
    if (! g.clipRegionIntersects (getLocalBounds().removeFromBottom (31))) return;
    g.setColour (muted);
    auto hint = juce::String::fromUTF8 ("Double-click to reset   ·   Right-click to edit");
    if (dragging >= 0)
    {
        const auto i = static_cast<std::size_t> (dragging);
        hint = dragging < bandCount ? juce::String (bandNames[i]) + "  " + juce::String (value (*parameters[i]), 1) + "%"
                                   : frequencyText (value (*parameters[i]));
    }
    g.drawText (hint,
                getLocalBounds().removeFromBottom (31), juce::Justification::centred);
}

void SpectrumPanel::resized()
{
    reset.setBounds (getWidth() - 80, 12, 64, 32);
    const auto bounds = plot().toNearestInt();
    const auto top = bounds.getBottom() + 24;
    const auto half = bounds.getWidth() / 2;
    for (std::size_t i = 0; i < crossoverFields.size(); ++i)
    {
        const auto left = bounds.getX() + static_cast<int> (i) * half;
        crossoverLabels[i].setBounds (left, top, 81, 32);
        crossoverFields[i].setBounds (left + 82, top, 112, 32);
    }
}

void SpectrumPanel::mouseMove (const juce::MouseEvent& event)
{
    if (const auto next = handleAt (event.position); next != hovered)
        setHovered (next);
}

void SpectrumPanel::mouseExit (const juce::MouseEvent&)
{
    if (dragging < 0) setHovered (-1);
}

void SpectrumPanel::mouseDown (const juce::MouseEvent& event)
{
    const auto handle = handleAt (event.position);
    if (handle < 0 || dragging >= 0) return;
    if (event.mods.isPopupMenu())
    {
        openEntry (handle, event.getPosition());
        return;
    }
    if (! event.mods.isLeftButtonDown()) return;

    closeEntry (true);
    auto& parameter = *parameters[static_cast<std::size_t> (handle)];
    if (event.getNumberOfClicks() >= 2)
    {
        dereverb::EditorHistory::Edit edit (processor.editorHistory, parameter);
        setValue (parameter, parameter.getDefaultValue());
        setHovered (handleAt (event.position));
        return;
    }

    const auto bounds = plot();
    dragging = handle;
    dragOffset = handle < bandCount ? strengthY (handle, bounds) - event.position.y
        : bandEdges (bounds)[static_cast<std::size_t> (handle - bandCount + 1)] - event.position.x;
    dragEdit.emplace (processor.editorHistory, parameter);
    parameter.beginChangeGesture();
    setHovered (handle);
}

void SpectrumPanel::mouseDrag (const juce::MouseEvent& event)
{
    if (dragging < 0) return;
    const auto bounds = plot();
    auto& parameter = *parameters[static_cast<std::size_t> (dragging)];
    if (dragging < bandCount)
    {
        const auto range = strengthRange (bounds);
        const auto normal = (range.getBottom() - event.position.y - dragOffset) / range.getHeight();
        const auto strength = parameter.convertFrom0to1 (std::clamp (normal, 0.0f, 1.0f));
        parameter.setValueNotifyingHost (parameter.convertTo0to1 (strength));
    }
    else
    {
        const auto normal = std::clamp ((event.position.x + dragOffset - bounds.getX()) / bounds.getWidth(), 0.0f, 1.0f);
        const auto frequency = firstHz * std::pow (lastHz() / firstHz, normal);
        parameter.setValueNotifyingHost (parameter.convertTo0to1 (frequency));
    }
    repaint();
}

void SpectrumPanel::mouseUp (const juce::MouseEvent& event)
{
    if (dragging < 0) return;
    parameters[static_cast<std::size_t> (dragging)]->endChangeGesture();
    dragEdit.reset();
    dragging = -1;
    setHovered (handleAt (event.position));
}

void SpectrumPanel::openEntry (int handle, juce::Point<int> position)
{
    closeEntry (true);
    editing = handle;
    valueEntry.setColour (juce::TextEditor::focusedOutlineColourId, handle < bandCount ? strengthColour : palette::violet);
    const auto& parameter = *parameters[static_cast<std::size_t> (handle)];
    valueEntry.setName (parameter.getName (100) + (handle < bandCount ? " (%)" : " (Hz)"));
    valueEntry.setText (juce::String (value (parameter), handle < bandCount ? 1 : 0), false);
    valueEntry.setBounds (juce::Rectangle<int> (88, 32).withCentre (position).constrainedWithin (getLocalBounds().reduced (6)));
    valueEntry.setVisible (true);
    valueEntry.grabKeyboardFocus();
    valueEntry.selectAll();
    repaint();
}

void SpectrumPanel::closeEntry (bool commit)
{
    if (editing < 0) return;
    const auto handle = std::exchange (editing, -1);
    if (commit)
    {
        if (const auto number = numericValue (valueEntry.getText()))
        {
            auto& parameter = *parameters[static_cast<std::size_t> (handle)];
            dereverb::EditorHistory::Edit edit (processor.editorHistory, parameter);
            setValue (parameter, parameter.convertTo0to1 (*number));
        }
    }
    valueEntry.setVisible (false);
    repaint();
}
