# JUCE 8.0.12 only checks VBlankThread's exit flag after a successful DXGI wait.
# Wine can return errors continuously, causing stopThread(-1) to wait forever
# when the last editor is removed. Also, no refresh notifications means no
# software redraws. Check exit on every iteration and pace failed waits at 60 Hz.
# Generate a private module wrapper rather than changing the vendor source.
if(WIN32)
    set(dereverb_gui_module "${JUCE_MODULES_DIR}/juce_gui_basics")
    file(READ "${dereverb_gui_module}/native/juce_VBlank_windows.cpp" dereverb_vblank_code)
    set(dereverb_vblank_old [=[
    void run() override
    {
        for (;;)
        {
            if (output->WaitForVBlank() == S_OK)
            {
                const auto now = Time::getMillisecondCounterHiRes();

                if (now - lastVBlankEvent.exchange (now) < 1.0)
                    sleep (1);

                const auto stateToRead = state.fetch_or (flagPaintPending);

                if ((stateToRead & flagExit) != 0)
                    return;

                if ((stateToRead & flagPaintPending) != 0)
                    continue;

                triggerAsyncUpdate();
            }
            else
            {
                sleep (1);
            }
        }
    }

]=])
    set(dereverb_vblank_new [=[
    void run() override
    {
        for (;;)
        {
            if ((state.load() & flagExit) != 0)
                return;

            // Wine may not implement the DXGI wait for this output. Keep
            // delivering repaint notifications at about 60 Hz on failures,
            // rather than leaving deferred software redraws queued forever.
            if (output->WaitForVBlank() != S_OK)
                sleep (16);

            const auto now = Time::getMillisecondCounterHiRes();
            if (now - lastVBlankEvent.exchange (now) < 1.0)
                sleep (1);

            const auto stateToRead = state.fetch_or (flagPaintPending);
            if ((stateToRead & flagExit) != 0)
                return;
            if ((stateToRead & flagPaintPending) != 0)
                continue;

            triggerAsyncUpdate();
        }
    }

]=])
    string(FIND "${dereverb_vblank_code}" "${dereverb_vblank_old}" dereverb_vblank_match)
    if(dereverb_vblank_match EQUAL -1)
        message(FATAL_ERROR "JUCE VBlank loop changed; review the Windows shutdown fix")
    endif()
    string(REPLACE "${dereverb_vblank_old}" "${dereverb_vblank_new}" dereverb_vblank_code "${dereverb_vblank_code}")
    set(dereverb_vblank_file "${CMAKE_CURRENT_BINARY_DIR}/juce_VBlank_shutdown_windows.cpp")
    file(CONFIGURE OUTPUT "${dereverb_vblank_file}" CONTENT "${dereverb_vblank_code}" @ONLY)
    file(READ "${dereverb_gui_module}/juce_gui_basics.cpp" dereverb_gui_code)
    set(dereverb_vblank_include "#include \"native/juce_VBlank_windows.cpp\"")
    string(FIND "${dereverb_gui_code}" "${dereverb_vblank_include}" dereverb_gui_match)
    if(dereverb_gui_match EQUAL -1)
        message(FATAL_ERROR "JUCE GUI includes changed; review the Windows shutdown fix")
    endif()
    string(REPLACE "${dereverb_vblank_include}" "#include \"${dereverb_vblank_file}\"" dereverb_gui_code "${dereverb_gui_code}")
    set(dereverb_gui_file "${CMAKE_CURRENT_BINARY_DIR}/DeReverbJuceGuiBasics.cpp")
    file(CONFIGURE OUTPUT "${dereverb_gui_file}" CONTENT "${dereverb_gui_code}" @ONLY)
    get_target_property(dereverb_gui_target juce::juce_gui_basics ALIASED_TARGET)
    get_target_property(dereverb_gui_sources ${dereverb_gui_target} INTERFACE_SOURCES)
    list(TRANSFORM dereverb_gui_sources REPLACE "^${dereverb_gui_module}/juce_gui_basics.cpp$" "${dereverb_gui_file}")
    set_property(TARGET ${dereverb_gui_target} PROPERTY INTERFACE_SOURCES "${dereverb_gui_sources}")
    target_include_directories(${dereverb_gui_target} SYSTEM INTERFACE "${dereverb_gui_module}")
endif()
