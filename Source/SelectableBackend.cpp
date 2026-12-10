#include "SelectableBackend.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace dereverb
{
namespace
{
class SelectableBackend final : public EnhancementBackend
{
public:
    SelectableBackend (std::vector<std::unique_ptr<EnhancementBackend>> choices,
                       std::function<int()> selection)
        : models (std::move (choices)), requested (std::move (selection))
    {
        if (models.empty()) throw std::runtime_error ("At least one selectable model is required");
        const auto& a = models[0]->info();
        for (const auto& model : models)
        {
            const auto& b = model->info();
            if (a.sampleRate != b.sampleRate || a.hopSize != b.hopSize
                || a.intrinsicLatency != b.intrinsicLatency || a.schedulingAllowance != b.schedulingAllowance
                || a.additionalTail != b.additionalTail || a.resamplingPhaseReference != b.resamplingPhaseReference
                || a.handlesSilenceInternally != b.handlesSilenceInternally)
                throw std::runtime_error ("Selectable models must have identical timing");
        }
        scratch.resize (static_cast<std::size_t> (a.hopSize));
        reset();
    }
    const BackendInfo& info() const noexcept override { return models[0]->info(); }
    void reset() override
    {
        for (auto& model : models) model->reset();
        active = selected();
        if (! models[static_cast<std::size_t> (active)]->readyForSelection())
            active = models.size() > 1 ? 1 : 0;
        target = active;
        transitionHop = -1;
    }
    bool copyStateFrom (const EnhancementBackend& source) override
    {
        const auto* other = dynamic_cast<const SelectableBackend*> (&source);
        if (! other) return false;
        for (std::size_t i = 0; i < models.size(); ++i)
            if (! models[i]->copyStateFrom (*other->models[i])) return false;
        active = other->active;
        target = other->target;
        transitionHop = other->transitionHop;
        return true;
    }
    void processHop (const float* input, float* output) override
    {
        beginTransition();
        models[static_cast<std::size_t> (active)]->processHop(input,output);
        if (transitionHop < 0) return;
        models[static_cast<std::size_t> (target)]->processHop(input,scratch.data());
        blend(output,scratch.data());
        advance();
    }


private:
    bool beginTransition()
    {
        const auto selection=selected();
        if (transitionHop>=0 || selection==active
            || !models[static_cast<std::size_t>(selection)]->readyForSelection())
            return false;
        target=selection;
        models[static_cast<std::size_t>(target)]->reset();
        transitionHop=0;
        return true;
    }

    int warmHops() const noexcept
    {
        return (info().sampleRate*3/10+info().hopSize-1)/info().hopSize;
    }

    int fadeHops() const noexcept
    {
        return (info().sampleRate/10+info().hopSize-1)/info().hopSize;
    }

    void blend(float* output,const float* incoming) const
    {
        const auto hop=info().hopSize;
        const auto warmup=warmHops();
        if (transitionHop>=warmup)
            for (int i=0;i<hop;++i)
            {
                const auto mix=static_cast<float>((transitionHop-warmup)*hop+i+1)
                               /static_cast<float>(fadeHops()*hop);
                output[i]+=mix*(incoming[i]-output[i]);
            }
    }

    void advance()
    {
        if (++transitionHop==warmHops()+fadeHops())
        {
            active=target;
            transitionHop=-1;
        }
    }

    int selected() const { return std::clamp (requested(), 0, static_cast<int> (models.size())-1); }
    std::vector<std::unique_ptr<EnhancementBackend>> models;
    std::function<int()> requested;
    std::vector<float> scratch;
    int active = 0, target = 0, transitionHop = -1;
};
}
std::unique_ptr<EnhancementBackend> makeSelectableBackend (
    std::unique_ptr<EnhancementBackend> economy,
    std::unique_ptr<EnhancementBackend> cpu,
    std::function<int()> requestedMode)
{
    std::vector<std::unique_ptr<EnhancementBackend>> models;
    models.push_back (std::move (economy)); models.push_back (std::move (cpu));
    return makeSelectableBackend (std::move (models), std::move (requestedMode));
}
std::unique_ptr<EnhancementBackend> makeSelectableBackend (
    std::vector<std::unique_ptr<EnhancementBackend>> models, std::function<int()> requested)
{
    return std::make_unique<SelectableBackend> (std::move (models), std::move (requested));
}
}
