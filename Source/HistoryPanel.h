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

    void resized() override { pause.setBounds (getWidth() - 28, 0, 24, 21); }

    void mouseDown (const juce::MouseEvent&) override { toggleHold(); }

    void toggleHold()
    {
        held = ! held;
        pause.setToggleState (held, juce::dontSendNotification);
        pause.setTooltip (held ? "Resume history" : "Pause history");
        if (held) { snapshot = data; heldPosition = position; heldCount = count; }
        repaint();
    }

    void refresh (dereverb::HistoryFeed& feed)
    {
        bool changed = false;
        feed.drain ([&] (const Column& c)
        {
            if (c.discontinuity) position = count = silent = 0;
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
            count = std::min (size, count + 1);
            changed = true;
        });
        if (changed && ! held) repaint (32, 23, getWidth() - 38, getHeight() - 25);
    }

    void paint (juce::Graphics& g) override
    {
        namespace palette = dereverb::signalColours;
        const auto n = held ? heldCount : count;
        const auto start = held ? heldPosition : position;
        const auto& samples = held ? snapshot : data;
        palette::drawLegend (g, 34, 0);
        g.setFont (juce::FontOptions { 13.0f });
        g.setColour (palette::secondary);
        g.drawText ("4 s", pause.getX() - 44, 0, 36, 20, juce::Justification::centredRight);
        constexpr int left = 34, top = 26;
        const int width = getWidth() - left - 8, height = getHeight() - top - 8;
        g.setColour (palette::plotBackground);
        g.fillRect (left, top, width, height);
        g.setFont (juce::FontOptions { 12.0f });
        for (int i = 0; i <= 4; ++i)
        {
            const auto y = top + i * height / 4;
            g.setColour (palette::grid);
            g.drawHorizontalLine (y, left, left + width);
            g.drawVerticalLine (left + i * width / 4, float (top), float (top + height));
            g.setColour (palette::muted);
            g.drawText (juce::String (-18 * i), 0, y - 8, 28, 16, juce::Justification::centredRight);
        }
        if (n == 0) return;
        const auto trace = [&] (float Column::*field, juce::Colour colour, juce::Colour fill, float widthPx)
        {
            juce::Path path;
            const float bottom = float (top + height);
            path.startNewSubPath (left + float (size - n) * float (width) / size, bottom);
            for (int i = size - n; i < size; ++i)
            {
                const auto peak = samples[static_cast<std::size_t> ((start + i) % size)].*field;
                const float db = juce::jlimit (-72.0f, 0.0f, juce::Decibels::gainToDecibels (peak, -72.0f));
                path.lineTo (left + float (i + 1) * float (width) / size, float (top) - db * float (height) / 72.0f);
            }
            g.setColour (colour);
            g.strokePath (path, juce::PathStrokeType (widthPx, juce::PathStrokeType::beveled));
            path.lineTo (float (left + width), bottom);
            path.closeSubPath();
            g.setColour (fill);
            g.fillPath (path);
        };
        trace (&Column::original, palette::original, palette::inputFill, 1.2f);
        trace (&Column::processed, palette::processed, palette::processed.withAlpha (0.14f), 1.5f);
    }

private:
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
    using Column = dereverb::HistoryFeed::Column;
    static constexpr int size = dereverb::HistoryFeed::columns;
    std::array<Column, size> data {}, snapshot {};
    int position = 0, count = 0, silent = 0, heldPosition = 0, heldCount = 0;
    bool held = false;
};
