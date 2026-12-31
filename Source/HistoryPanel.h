#pragma once

#include <JuceHeader.h>
#include "HistoryFeed.h"
#include "SignalColours.h"

class HistoryPanel final : public juce::Component, public juce::SettableTooltipClient
{
public:
    HistoryPanel()
    {
        setName ("Signal history");
        setTooltip ("Original and processed peaks in dBFS, measured every 10 ms before Delta. Click to pause or resume the graph.");
        pause.setTooltip ("Pause history");
        pause.onClick = [this] { toggleHold(); };
        addAndMakeVisible (pause);
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
    }

    void resized() override { pending = size; pause.setBounds (getWidth() - 28, 0, 24, 21); }

    void mouseDown (const juce::MouseEvent&) override { toggleHold(); }

    void toggleHold()
    {
        held = ! held;
        if (! held) pending = size; // The cached image still shows the paused snapshot.
        pause.setToggleState (held, juce::dontSendNotification);
        pause.setTooltip (held ? "Resume history" : "Pause history");
        if (held) { snapshot = data; heldPosition = position; }
        repaint();
    }

    void refresh (dereverb::HistoryFeed& feed)
    {
        bool changed = false;
        feed.drain ([&] (const Column& c)
        {
            if (c.discontinuity && silent < size)
            {
                data.fill ({});
                position = 0;
                silent = size;
                if (! held) pending = size;
                changed = true;
            }
            // Once the last visible peak has scrolled out, skip identical
            // silent columns until new audio arrives.
            constexpr float floorGain = 0.00025118864f; // -72 dBFS
            if (std::max (c.original, c.processed) <= floorGain)
            {
                if (silent == size) return;
                ++silent;
            }
            else silent = 0;
            data[static_cast<std::size_t> (position)] = c;
            position = (position + 1) % size;
            if (! held) pending = std::min (size, pending + 1);
            changed = true;
        });
        if (changed && ! held) repaint (32, 23, getWidth() - 38, getHeight() - 25);
    }

    void paint (juce::Graphics& g) override
    {
        namespace palette = dereverb::signalColours;
        if (g.clipRegionIntersects ({ 0, 0, getWidth(), 22 }))
        {
            palette::drawLegend (g, 34, 0);
            g.setFont (juce::FontOptions { 13.0f });
            g.setColour (palette::secondary);
            g.drawText ("4 s", pause.getX() - 44, 0, 36, 20, juce::Justification::centredRight);
        }
        constexpr int left = 34, top = 26;
        const int width = getWidth() - left - 8, height = getHeight() - top - 8;
        if (width <= 0 || height <= 0 || ! g.clipRegionIntersects ({ 0, top - 8, getWidth(), height + 16 })) return;
        g.setColour (palette::plotBackground);
        g.fillRect (left, top, width, height);
        g.setFont (juce::FontOptions { 12.0f });
        for (int i = 0; i <= 4; ++i)
        {
            const auto y = top + i * height / 4;
            g.setColour (palette::grid);
            g.drawHorizontalLine (y, left, left + width);
            g.drawVerticalLine (left + i * width / 4, float (top), float (top + height));
            if (g.clipRegionIntersects ({ 0, y - 8, 28, 16 }))
            {
                g.setColour (palette::muted);
                g.drawText (juce::String (-18 * i), 0, y - 8, 28, 16, juce::Justification::centredRight);
            }
        }
        if (! g.clipRegionIntersects ({ left, top, width, height })) return;
        drawHistory (g, { left, top, width, height });
    }

private:
    using Column = dereverb::HistoryFeed::Column;
    static constexpr int size = dereverb::HistoryFeed::columns;
    juce::Image traces;
    int pending = size;

    // Scroll at device resolution. Round absolute positions, never the step:
    // 400 columns must travel exactly one screen even at fractional DPI.
    void drawHistory (juce::Graphics& g, juce::Rectangle<int> plot)
    {
        const float scale = g.getInternalContext().getPhysicalPixelScaleFactor();
        const int width = std::max (1, juce::roundToInt (plot.getWidth() * scale));
        const int height = std::max (1, juce::roundToInt (plot.getHeight() * scale));
        if (traces.getWidth() != width || traces.getHeight() != height)
        {
            traces = juce::Image (juce::Image::ARGB, width, height, true, juce::SoftwareImageType());
            pending = size;
        }
        if (pending > 0)
        {
            const int start = held ? heldPosition : position;
            const auto pixel = [width] (int i) { return (i * width + size / 2) / size; };
            const auto shift = pixel (start + size) - pixel (start + size - pending);
            if (pending < size - 8 && width >= size)
            {
                traces.moveImageSection (0, 0, shift, 0, width - shift, height);
                // Repair the oldest segment's start at the floor and the
                // previous right endpoint, whose join changed on append.
                drawStrip (plot, 0, pixel (3));
                drawStrip (plot, width - shift - pixel (3), width);
            }
            else drawStrip (plot, 0, width);
            pending = 0;
        }
        g.setOpacity (1.0f);
        g.drawImage (traces, plot.toFloat());
    }

    void drawStrip (juce::Rectangle<int> plot, int x1, int x2)
    {
        namespace palette = dereverb::signalColours;
        const juce::Rectangle<int> strip { x1, 0, x2 - x1, traces.getHeight() };
        traces.clear (strip);
        juce::Graphics g (traces);
        g.reduceClipRegion (strip);
        const auto width = float (plot.getWidth()), height = float (plot.getHeight());
        const float sx = traces.getWidth() / width;
        g.addTransform (juce::AffineTransform::scale (sx, traces.getHeight() / height));
        const int start = held ? heldPosition : position;
        const auto& samples = held ? snapshot : data;
        // Include neighboring segments so the joins at the clip are intact.
        const int begin = std::max (0, x1 * size / traces.getWidth() - 3);
        const int limit = std::min (size, x2 * size / traces.getWidth() + 4);
        if (begin >= limit) return;
        // Preserve the fractional pixel left over after the integer scroll.
        // Each old point must land on the same pixel as a full redraw.
        const int remainder = (start * traces.getWidth() + size / 2) % size - size / 2;
        const float phase = float (remainder) / (size * sx);
        const auto trace = [&] (float Column::*field, juce::Colour colour, juce::Colour fill, float widthPx)
        {
            juce::Path path;
            path.preallocateSpace ((limit - begin + 3) * 3);
            path.startNewSubPath (phase + float (begin) * width / size, height);
            for (int i = begin; i < limit; ++i)
            {
                const auto peak = samples[static_cast<std::size_t> ((start + i) % size)].*field;
                const float db = juce::jlimit (-72.0f, 0.0f, juce::Decibels::gainToDecibels (peak, -72.0f));
                path.lineTo (phase + float (i + 1) * width / size, -db * height / 72.0f);
            }
            g.setColour (colour);
            g.strokePath (path, juce::PathStrokeType (widthPx, juce::PathStrokeType::beveled));
            path.lineTo (phase + float (limit) * width / size, height);
            path.closeSubPath();
            g.setColour (fill);
            g.fillPath (path);
        };
        trace (&Column::original, palette::original, palette::inputFill, 1.2f);
        trace (&Column::processed, palette::processed, palette::processed.withAlpha (0.14f), 1.5f);
    }

    struct PauseButton final : juce::Button
    {
        PauseButton() : juce::Button ("Pause history")
        {
            setMouseCursor (juce::MouseCursor::PointingHandCursor);
            setMouseClickGrabsKeyboardFocus (false);
        }

        void paintButton (juce::Graphics& g, bool hover, bool down) override
        {
            // Draw the transport icons directly so minimal font sets work too.
            const auto ink = getToggleState() ? dereverb::signalColours::monitor : dereverb::signalColours::secondary;
            if (hover || down || hasKeyboardFocus (false) || getToggleState())
            {
                g.setColour (ink.withAlpha (down ? 0.26f : 0.13f));
                g.fillRoundedRectangle (getLocalBounds().toFloat(), 5);
            }
            g.setColour (ink);
            if (getToggleState())
            {
                juce::Path play;
                play.addTriangle (8, 5, 17, 10.5f, 8, 16);
                g.fillPath (play);
            }
            else
            {
                g.fillRoundedRectangle (8, 5, 3, 11, 0.8f);
                g.fillRoundedRectangle (13, 5, 3, 11, 0.8f);
            }
        }
    } pause;
    // The full four-second window exists from the first paint. No audio
    // or timer-driven scrolling is needed to draw the silent baseline.
    std::array<Column, size> data {}, snapshot {};
    int position = 0, silent = size, heldPosition = 0;
    bool held = false;
};
