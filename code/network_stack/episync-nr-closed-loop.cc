// SPDX-License-Identifier: GPL-2.0-only
//
// EpiSync-E closed-loop system experiment for ns-3.48 + 5G-LENA 5.0.
// Query, report, grant, and task packets all traverse the simulated NR/EPC path.
// Full UE state is read only after each decision to compute an instrumentation-only
// oracle regret; it is never exposed to a non-oracle policy.

#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("EpiSyncNrClosedLoop");

namespace
{

constexpr uint16_t kControllerPort = 9000;
constexpr uint16_t kUePort = 9001;
constexpr uint32_t kControlPacketBytes = 96;
constexpr uint32_t kTaskPacketBytes = 1200;
constexpr uint32_t kWireHeaderBytes = 31;

enum class MessageType : uint8_t
{
    QUERY = 1,
    REPORT = 2,
    GRANT = 3,
    TASK = 4
};

class EpiSyncHeader : public Header
{
  public:
    EpiSyncHeader() = default;

    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::EpiSyncHeader")
                                .SetParent<Header>()
                                .SetGroupName("Applications")
                                .AddConstructor<EpiSyncHeader>();
        return tid;
    }

    TypeId GetInstanceTypeId() const override
    {
        return GetTypeId();
    }

    uint32_t GetSerializedSize() const override
    {
        return kWireHeaderBytes;
    }

    void Serialize(Buffer::Iterator i) const override
    {
        i.WriteU8(static_cast<uint8_t>(m_type));
        i.WriteHtonU16(m_ueId);
        i.WriteHtonU32(m_epoch);
        i.WriteHtonU16(m_queue);
        i.WriteHtonU16(m_urgent);
        i.WriteHtonU32(m_taskId);
        i.WriteHtonU64(m_timestampNs);
        i.WriteHtonU64(m_deadlineNs);
    }

    uint32_t Deserialize(Buffer::Iterator i) override
    {
        m_type = static_cast<MessageType>(i.ReadU8());
        m_ueId = i.ReadNtohU16();
        m_epoch = i.ReadNtohU32();
        m_queue = i.ReadNtohU16();
        m_urgent = i.ReadNtohU16();
        m_taskId = i.ReadNtohU32();
        m_timestampNs = i.ReadNtohU64();
        m_deadlineNs = i.ReadNtohU64();
        return GetSerializedSize();
    }

    void Print(std::ostream& os) const override
    {
        os << "type=" << static_cast<uint32_t>(m_type) << " ue=" << m_ueId
           << " epoch=" << m_epoch << " q=" << m_queue << " urgent=" << m_urgent;
    }

    MessageType m_type{MessageType::QUERY};
    uint16_t m_ueId{0};
    uint32_t m_epoch{0};
    uint16_t m_queue{0};
    uint16_t m_urgent{0};
    uint32_t m_taskId{0};
    uint64_t m_timestampNs{0};
    uint64_t m_deadlineNs{0};
};

NS_OBJECT_ENSURE_REGISTERED(EpiSyncHeader);

Ptr<Packet>
MakeWirePacket(const EpiSyncHeader& header, uint32_t bytes)
{
    NS_ABORT_MSG_IF(bytes < header.GetSerializedSize(), "Wire packet smaller than header");
    Ptr<Packet> packet = Create<Packet>(bytes - header.GetSerializedSize());
    packet->AddHeader(header);
    return packet;
}

struct Task
{
    uint32_t id;
    Time born;
    Time deadline;
};

class TaskUeApplication : public Application
{
  public:
    void Configure(uint16_t ueId,
                   Ipv4Address controller,
                   uint64_t stream,
                   bool loadShift,
                   Time shiftTime,
                   Time generationStop)
    {
        m_ueId = ueId;
        m_controller = controller;
        m_loadShift = loadShift;
        m_shiftTime = shiftTime;
        m_generationStop = generationStop;
        m_rng = CreateObject<UniformRandomVariable>();
        m_rng->SetStream(stream);
    }

    uint32_t QueueSize() const
    {
        return static_cast<uint32_t>(m_tasks.size());
    }

    uint32_t UrgentCount() const
    {
        const Time now = Simulator::Now();
        return std::count_if(m_tasks.begin(), m_tasks.end(), [now](const Task& task) {
            return task.deadline - now <= MilliSeconds(25);
        });
    }

    double TrueDecisionScore() const
    {
        return static_cast<double>(QueueSize()) + 3.0 * static_cast<double>(UrgentCount());
    }

    uint64_t Generated() const
    {
        return m_generated;
    }

    uint64_t Expired() const
    {
        return m_expired;
    }

    uint64_t TaskTx() const
    {
        return m_taskTx;
    }

    uint64_t ReportTx() const
    {
        return m_reportTx;
    }

    uint64_t Unfinished() const
    {
        return m_tasks.size();
    }

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        NS_ABORT_MSG_IF(m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), kUePort)) < 0,
                        "UE UDP bind failed");
        m_socket->SetRecvCallback(MakeCallback(&TaskUeApplication::HandleRead, this));
        m_generationEvent = Simulator::Schedule(MilliSeconds(1),
                                                &TaskUeApplication::GenerateStep,
                                                this);
    }

    void StopApplication() override
    {
        if (m_generationEvent.IsPending())
        {
            Simulator::Cancel(m_generationEvent);
        }
        if (m_socket)
        {
            m_socket->Close();
        }
    }

    void GenerateStep()
    {
        ExpireTasks();
        if (Simulator::Now() <= m_generationStop)
        {
            const double pUp = 0.055;
            const double pDown = 0.075;
            const double transition = m_rng->GetValue();
            if (!m_highState && transition < pUp)
            {
                m_highState = true;
            }
            else if (m_highState && transition < pDown)
            {
                m_highState = false;
            }

            const double nominalArrivalProbability = m_highState ? 0.64 : 0.16;
            const bool shifted = m_loadShift && Simulator::Now() >= m_shiftTime;
            const double arrivalProbability =
                std::min(0.99, nominalArrivalProbability * (shifted ? 1.35 : 1.0));
            if (m_rng->GetValue() < arrivalProbability)
            {
                const Time now = Simulator::Now();
                const Time slack = m_highState ? MilliSeconds(45) : MilliSeconds(70);
                m_tasks.push_back({m_nextTaskId++, now, now + slack});
                ++m_generated;
            }
            m_generationEvent = Simulator::Schedule(MilliSeconds(10),
                                                    &TaskUeApplication::GenerateStep,
                                                    this);
        }
    }

    void ExpireTasks()
    {
        const Time now = Simulator::Now();
        while (!m_tasks.empty() && m_tasks.front().deadline < now)
        {
            m_tasks.pop_front();
            ++m_expired;
        }
    }

    void HandleRead(Ptr<Socket> socket)
    {
        Address from;
        while (Ptr<Packet> packet = socket->RecvFrom(from))
        {
            EpiSyncHeader header;
            if (packet->RemoveHeader(header) != kWireHeaderBytes)
            {
                continue;
            }
            ExpireTasks();
            if (header.m_type == MessageType::QUERY)
            {
                EpiSyncHeader report;
                report.m_type = MessageType::REPORT;
                report.m_ueId = m_ueId;
                report.m_epoch = header.m_epoch;
                report.m_queue = std::min<uint32_t>(QueueSize(), 65535);
                report.m_urgent = std::min<uint32_t>(UrgentCount(), 65535);
                report.m_timestampNs = header.m_timestampNs;
                socket->SendTo(MakeWirePacket(report, kControlPacketBytes),
                               0,
                               InetSocketAddress(m_controller, kControllerPort));
                ++m_reportTx;
            }
            else if (header.m_type == MessageType::GRANT)
            {
                constexpr uint32_t grantBatch = 2;
                for (uint32_t sent = 0; sent < grantBatch && !m_tasks.empty(); ++sent)
                {
                    const Task task = m_tasks.front();
                    m_tasks.pop_front();
                    EpiSyncHeader taskHeader;
                    taskHeader.m_type = MessageType::TASK;
                    taskHeader.m_ueId = m_ueId;
                    taskHeader.m_epoch = header.m_epoch;
                    taskHeader.m_taskId = task.id;
                    taskHeader.m_timestampNs = task.born.GetNanoSeconds();
                    taskHeader.m_deadlineNs = task.deadline.GetNanoSeconds();
                    socket->SendTo(MakeWirePacket(taskHeader, kTaskPacketBytes),
                                   0,
                                   InetSocketAddress(m_controller, kControllerPort));
                    ++m_taskTx;
                }
            }
        }
    }

    uint16_t m_ueId{0};
    Ipv4Address m_controller;
    Ptr<Socket> m_socket;
    Ptr<UniformRandomVariable> m_rng;
    EventId m_generationEvent;
    Time m_generationStop;
    Time m_shiftTime;
    bool m_loadShift{false};
    bool m_highState{false};
    uint32_t m_nextTaskId{1};
    std::deque<Task> m_tasks;
    uint64_t m_generated{0};
    uint64_t m_expired{0};
    uint64_t m_reportTx{0};
    uint64_t m_taskTx{0};
};

class ControllerApplication : public Application
{
  public:
    struct Belief
    {
        double mean{0.5};
        double variance{2.0};
        uint32_t age{5};
        uint32_t reportedUrgent{0};
        uint32_t reportEpoch{0};
    };

    struct PendingQuery
    {
        uint32_t ue{0};
        EventId timeout;
    };

    void Configure(std::string method,
                   std::vector<Ipv4Address> ueAddresses,
                   std::vector<Ptr<TaskUeApplication>> ueApps,
                   uint32_t queryBudget,
                   uint32_t grantBudget,
                   Time epochDuration,
                   Time queryStop,
                   uint32_t maxGateObservations,
                   std::string epochCsv)
    {
        m_method = std::move(method);
        m_ueAddresses = std::move(ueAddresses);
        m_ueApps = std::move(ueApps);
        m_queryBudget = std::min<uint32_t>(queryBudget, m_ueApps.size());
        m_grantBudget = std::min<uint32_t>(grantBudget, m_ueApps.size());
        m_epochDuration = epochDuration;
        m_queryStop = queryStop;
        m_maxGateObservations = std::max<uint32_t>(1, maxGateObservations);
        m_logEComponents.assign(m_rhoGrid.size(),
                                -std::numeric_limits<double>::infinity());
        m_maxMissingObservations = m_maxGateObservations + 30;
        m_logMissingComponents.assign(m_missingQGrid.size(),
                                      -std::numeric_limits<double>::infinity());
        m_beliefs.resize(m_ueApps.size());
        m_missingEwma.assign(m_ueApps.size(), 0.02);
        m_reportFresh.assign(m_ueApps.size(), false);
        m_epochCsv.open(epochCsv, std::ofstream::out | std::ofstream::trunc);
        NS_ABORT_MSG_IF(!m_epochCsv.is_open(), "Cannot open epoch CSV " << epochCsv);
        m_epochCsv << "epoch,time_s,method,queries,grants,fresh_reports,alarm,reserve,"
                      "oracle_score,selected_true_score,regret\n";
    }

    uint64_t ControlTxPackets() const
    {
        return m_controlTxPackets;
    }
    uint64_t ControlRxPackets() const
    {
        return m_controlRxPackets;
    }
    uint64_t TaskRx() const
    {
        return m_taskRx;
    }
    uint64_t TaskOnTime() const
    {
        return m_taskOnTime;
    }
    uint64_t TaskLate() const
    {
        return m_taskLate;
    }
    uint32_t Epochs() const
    {
        return m_epoch;
    }
    double MeanRegret() const
    {
        return m_epoch > 0 ? m_totalRegret / m_epoch : 0.0;
    }
    double MeanReportRttMs() const
    {
        return Mean(m_reportRttMs);
    }
    double P95ReportRttMs()
    {
        return Percentile(m_reportRttMs, 0.95);
    }
    double MeanTaskDelayMs() const
    {
        return Mean(m_taskDelayMs);
    }
    double P95TaskDelayMs()
    {
        return Percentile(m_taskDelayMs, 0.95);
    }
    double ReserveRate() const
    {
        return m_epoch > 0 ? static_cast<double>(m_reservedEpochs) / m_epoch : 0.0;
    }
    bool Alarmed() const
    {
        return m_gateAlarmed;
    }
    uint32_t AlarmEpoch() const
    {
        return m_gateAlarmEpoch;
    }
    uint32_t GateObservations() const
    {
        return m_gateOnlineObservations;
    }
    double GateScaleUpper() const
    {
        return m_gateScaleUpper;
    }
    double GateMaxLogE() const
    {
        return m_gateMaxLogE;
    }
    uint32_t MissingObservations() const
    {
        return m_missingObservations;
    }
    uint32_t QueryTimeouts() const
    {
        return m_queryTimeouts;
    }
    uint32_t LateReports() const
    {
        return m_lateReports;
    }
    double MissingMaxLogE() const
    {
        return m_missingMaxLogE;
    }
    double JointMaxLogE() const
    {
        return m_jointMaxLogE;
    }

  private:
    static double Mean(const std::vector<double>& values)
    {
        if (values.empty())
        {
            return 0.0;
        }
        return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    }

    static double Percentile(std::vector<double>& values, double quantile)
    {
        if (values.empty())
        {
            return 0.0;
        }
        std::sort(values.begin(), values.end());
        const auto index =
            static_cast<size_t>(std::ceil(quantile * static_cast<double>(values.size())) - 1.0);
        return values[std::min(index, values.size() - 1)];
    }

    static double LogAddExp(double a, double b)
    {
        if (!std::isfinite(a))
        {
            return b;
        }
        if (!std::isfinite(b))
        {
            return a;
        }
        const double maximum = std::max(a, b);
        return maximum + std::log(std::exp(a - maximum) + std::exp(b - maximum));
    }

    static double PositivePartExpectation(double mean,
                                          double updateStd,
                                          double boundary,
                                          bool upper)
    {
        const double sigma = std::max(1e-9, updateStd);
        const double signedGap = upper ? mean - boundary : boundary - mean;
        const double z = signedGap / sigma;
        const double phi =
            std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
        const double cdf = 0.5 * std::erfc(-z / std::sqrt(2.0));
        return sigma * phi + signedGap * cdf;
    }

    void UpdateEGate(double rawNis)
    {
        if ((m_method != "episync" && m_method != "episync_joint") || m_gateAlarmed)
        {
            return;
        }
        constexpr uint32_t calibrationPrefix = 30;
        constexpr double chiSquareLower025Df30 = 16.79077226556663;
        if (m_gateCalibrationObservations < calibrationPrefix)
        {
            m_gateCalibrationNis += rawNis;
            ++m_gateCalibrationObservations;
            if (m_gateCalibrationObservations == calibrationPrefix)
            {
                m_gateScaleUpper =
                    std::max(1e-9, m_gateCalibrationNis / chiSquareLower025Df30);
            }
            return;
        }
        if (m_gateOnlineObservations >= m_maxGateObservations)
        {
            return;
        }

        const double y = rawNis / m_gateScaleUpper;
        const double startLogWeight =
            -std::log(static_cast<double>(m_maxGateObservations * m_rhoGrid.size()));
        for (size_t j = 0; j < m_rhoGrid.size(); ++j)
        {
            const double rho = m_rhoGrid[j];
            const double logLr =
                -0.5 * std::log(rho) + 0.5 * (1.0 - 1.0 / rho) * y;
            m_logEComponents[j] =
                logLr + LogAddExp(m_logEComponents[j], startLogWeight);
        }
        ++m_gateOnlineObservations;
        double logActive = -std::numeric_limits<double>::infinity();
        for (double component : m_logEComponents)
        {
            logActive = LogAddExp(logActive, component);
        }
        const double futureMass =
            std::max(0.0,
                     1.0 - static_cast<double>(m_gateOnlineObservations) /
                               m_maxGateObservations);
        const double logE =
            futureMass > 0.0 ? LogAddExp(logActive, std::log(futureMass)) : logActive;
        m_queueCurrentLogE = logE;
        m_gateMaxLogE = std::max(m_gateMaxLogE, logE);
        // alpha=0.025, paired with delta=0.025 prefix-scale coverage.
        if (m_method == "episync" && logE >= std::log(40.0))
        {
            m_gateAlarmed = true;
            m_gateAlarmEpoch = m_epoch;
        }
        EvaluateJointGate();
    }

    void EvaluateJointGate()
    {
        if (m_method != "episync_joint" || m_gateAlarmed)
        {
            return;
        }
        const double logHalf = std::log(0.5);
        const double logJoint = LogAddExp(m_queueCurrentLogE + logHalf,
                                         m_missingCurrentLogE + logHalf);
        m_jointMaxLogE = std::max(m_jointMaxLogE, logJoint);
        if (logJoint >= std::log(40.0))
        {
            m_gateAlarmed = true;
            m_gateAlarmEpoch = m_epoch;
        }
    }

    void UpdateMissingGate(bool missing)
    {
        if (m_method != "episync_joint" || m_gateAlarmed ||
            m_missingObservations >= m_maxMissingObservations)
        {
            return;
        }
        constexpr double nominalMissingProbability = 0.02;
        const double startLogWeight =
            -std::log(static_cast<double>(m_maxMissingObservations *
                                         m_missingQGrid.size()));
        for (size_t j = 0; j < m_missingQGrid.size(); ++j)
        {
            const double alternative = m_missingQGrid[j];
            const double logLr =
                missing ? std::log(alternative / nominalMissingProbability)
                        : std::log((1.0 - alternative) /
                                   (1.0 - nominalMissingProbability));
            m_logMissingComponents[j] =
                logLr + LogAddExp(m_logMissingComponents[j], startLogWeight);
        }
        ++m_missingObservations;
        double logActive = -std::numeric_limits<double>::infinity();
        for (double component : m_logMissingComponents)
        {
            logActive = LogAddExp(logActive, component);
        }
        const double futureMass =
            std::max(0.0,
                     1.0 - static_cast<double>(m_missingObservations) /
                               m_maxMissingObservations);
        const double logE =
            futureMass > 0.0 ? LogAddExp(logActive, std::log(futureMass)) : logActive;
        m_missingCurrentLogE = logE;
        m_missingMaxLogE = std::max(m_missingMaxLogE, logE);
        EvaluateJointGate();
    }

    static uint64_t QueryKey(uint32_t epoch, uint32_t ue)
    {
        return (static_cast<uint64_t>(epoch) << 32) | ue;
    }

    void ResolveQueryOutcome(uint32_t ue, bool missing)
    {
        constexpr double ewmaRate = 0.10;
        m_missingEwma[ue] =
            std::max(0.02,
                     (1.0 - ewmaRate) * m_missingEwma[ue] +
                         ewmaRate * (missing ? 1.0 : 0.0));
        if (missing)
        {
            ++m_queryTimeouts;
        }
        UpdateMissingGate(missing);
    }

    void HandleQueryTimeout(uint64_t key)
    {
        auto pending = m_pendingQueries.find(key);
        if (pending == m_pendingQueries.end())
        {
            return;
        }
        ResolveQueryOutcome(pending->second.ue, true);
        m_pendingQueries.erase(pending);
    }

    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        NS_ABORT_MSG_IF(
            m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), kControllerPort)) < 0,
            "Controller UDP bind failed");
        m_socket->SetRecvCallback(MakeCallback(&ControllerApplication::HandleRead, this));
        m_epochEvent = Simulator::Schedule(MilliSeconds(1),
                                           &ControllerApplication::BeginEpoch,
                                           this);
    }

    void StopApplication() override
    {
        if (m_epochEvent.IsPending())
        {
            Simulator::Cancel(m_epochEvent);
        }
        if (m_decisionEvent.IsPending())
        {
            Simulator::Cancel(m_decisionEvent);
        }
        for (auto& [key, pending] : m_pendingQueries)
        {
            (void)key;
            if (pending.timeout.IsPending())
            {
                Simulator::Cancel(pending.timeout);
            }
        }
        m_pendingQueries.clear();
        if (m_socket)
        {
            m_socket->Close();
        }
        if (m_epochCsv.is_open())
        {
            m_epochCsv.flush();
            m_epochCsv.close();
        }
    }

    std::vector<uint32_t> RankTop(const std::vector<double>& scores, uint32_t count) const
    {
        std::vector<uint32_t> order(scores.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&scores](uint32_t a, uint32_t b) {
            if (scores[a] == scores[b])
            {
                return a < b;
            }
            return scores[a] > scores[b];
        });
        order.resize(std::min<uint32_t>(count, order.size()));
        return order;
    }

    std::vector<uint32_t> SelectQueries()
    {
        const uint32_t n = m_beliefs.size();
        constexpr double observationVariance = 0.05;
        std::vector<double> actionScores(n);
        std::vector<double> uncertainty(n);
        for (uint32_t i = 0; i < n; ++i)
        {
            actionScores[i] =
                m_beliefs[i].mean + 3.0 * static_cast<double>(m_beliefs[i].reportedUrgent);
            uncertainty[i] = std::sqrt(std::max(1e-12, m_beliefs[i].variance));
        }
        const auto currentActions = RankTop(actionScores, m_grantBudget);
        std::vector<bool> selectedMask(n, false);
        for (uint32_t ue : currentActions)
        {
            selectedMask[ue] = true;
        }
        double weakestSelected = std::numeric_limits<double>::infinity();
        double strongestExcluded = -std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < n; ++i)
        {
            if (selectedMask[i])
            {
                weakestSelected = std::min(weakestSelected, actionScores[i]);
            }
            else
            {
                strongestExcluded = std::max(strongestExcluded, actionScores[i]);
            }
        }
        std::vector<double> voi(n, 0.0);
        std::vector<double> information(n, 0.0);
        std::vector<double> deliveryVoi(n, 0.0);
        std::vector<double> deliveredCoverage(n, 0.0);
        for (uint32_t i = 0; i < n; ++i)
        {
            const double variance = std::max(1e-12, m_beliefs[i].variance);
            const double updateStd =
                std::sqrt(variance * variance / (variance + observationVariance));
            voi[i] = selectedMask[i]
                         ? PositivePartExpectation(actionScores[i],
                                                   updateStd,
                                                   strongestExcluded,
                                                   false)
                         : PositivePartExpectation(actionScores[i],
                                                   updateStd,
                                                   weakestSelected,
                                                   true);
            information[i] = 0.5 * std::log1p(variance / observationVariance);
            const double successProbability =
                std::clamp(1.0 - m_missingEwma[i], 0.10, 0.995);
            deliveryVoi[i] = successProbability * voi[i];
            deliveredCoverage[i] =
                successProbability * variance * variance /
                (variance + observationVariance);
        }
        std::vector<uint32_t> selected;
        m_epochReserved = false;

        if (m_method == "rr")
        {
            for (uint32_t j = 0; j < m_queryBudget; ++j)
            {
                selected.push_back((m_rrCursor + j) % n);
            }
            m_rrCursor = (m_rrCursor + m_queryBudget) % n;
            return selected;
        }

        if (m_method == "oracle")
        {
            std::vector<double> trueScores(n);
            for (uint32_t i = 0; i < n; ++i)
            {
                trueScores[i] = m_ueApps[i]->TrueDecisionScore();
            }
            return RankTop(trueScores, m_queryBudget);
        }

        if (m_method == "aoi")
        {
            std::vector<double> ages(n);
            for (uint32_t i = 0; i < n; ++i)
            {
                ages[i] = m_beliefs[i].age;
            }
            return RankTop(ages, m_queryBudget);
        }
        if (m_method == "uncertainty")
        {
            return RankTop(uncertainty, m_queryBudget);
        }
        if (m_method == "efe")
        {
            const double voiScale = std::max(1e-12, *std::max_element(voi.begin(), voi.end()));
            const double informationScale =
                std::max(1e-12, *std::max_element(information.begin(), information.end()));
            std::vector<double> efe(n);
            for (uint32_t i = 0; i < n; ++i)
            {
                efe[i] = voi[i] / voiScale + information[i] / informationScale;
            }
            return RankTop(efe, m_queryBudget);
        }

        if (m_method == "delivery_voi")
        {
            return RankTop(deliveryVoi, m_queryBudget);
        }

        if (m_method == "episync_joint")
        {
            if (m_gateAlarmed && m_queryBudget > 0)
            {
                selected = RankTop(deliveredCoverage, 1);
                deliveryVoi[selected.front()] = -1e30;
                if (m_queryBudget > 1)
                {
                    auto rest = RankTop(deliveryVoi, m_queryBudget - 1);
                    selected.insert(selected.end(), rest.begin(), rest.end());
                }
                m_epochReserved = true;
                return selected;
            }
            return RankTop(deliveryVoi, m_queryBudget);
        }

        const bool reserveOne =
            m_method == "fixed" || (m_method == "episync" && m_gateAlarmed);
        if (reserveOne && m_queryBudget > 0)
        {
            selected = RankTop(uncertainty, 1);
            voi[selected.front()] = -1e30;
            if (m_queryBudget > 1)
            {
                auto rest = RankTop(voi, m_queryBudget - 1);
                selected.insert(selected.end(), rest.begin(), rest.end());
            }
            m_epochReserved = true;
            return selected;
        }
        return RankTop(voi, m_queryBudget);
    }

    void BeginEpoch()
    {
        ++m_epoch;
        std::fill(m_reportFresh.begin(), m_reportFresh.end(), false);
        for (Belief& belief : m_beliefs)
        {
            belief.age += 1;
            // The nominal Markov source has stationary high-state probability
            // 0.055/(0.055+0.075); its expected arrivals are 0.726 per 20 ms.
            // Known grants are subtracted below, so residuals represent model
            // or delivery mismatch instead of an omitted service transition.
            belief.mean = std::min(25.0, belief.mean + 0.7261538461538461);
            belief.variance = std::min(30.0, belief.variance + 0.55);
        }

        m_currentQueries = SelectQueries();
        if (m_epochReserved)
        {
            ++m_reservedEpochs;
        }
        for (uint32_t ue : m_currentQueries)
        {
            EpiSyncHeader header;
            header.m_type = MessageType::QUERY;
            header.m_ueId = ue;
            header.m_epoch = m_epoch;
            header.m_timestampNs = Simulator::Now().GetNanoSeconds();
            m_socket->SendTo(MakeWirePacket(header, kControlPacketBytes),
                             0,
                             InetSocketAddress(m_ueAddresses[ue], kUePort));
            ++m_controlTxPackets;
            const uint64_t key = QueryKey(m_epoch, ue);
            EventId timeout = Simulator::Schedule(MilliSeconds(40),
                                                  &ControllerApplication::HandleQueryTimeout,
                                                  this,
                                                  key);
            m_pendingQueries.emplace(key, PendingQuery{ue, timeout});
        }

        m_decisionEvent = Simulator::Schedule(MilliSeconds(15),
                                              &ControllerApplication::MakeGrantDecision,
                                              this);
        if (Simulator::Now() + m_epochDuration < m_queryStop)
        {
            m_epochEvent = Simulator::Schedule(m_epochDuration,
                                               &ControllerApplication::BeginEpoch,
                                               this);
        }
    }

    void MakeGrantDecision()
    {
        const uint32_t n = m_beliefs.size();
        std::vector<double> decisionScores(n);
        std::vector<double> trueScores(n);
        for (uint32_t i = 0; i < n; ++i)
        {
            decisionScores[i] =
                m_beliefs[i].mean + 3.0 * static_cast<double>(m_beliefs[i].reportedUrgent);
            trueScores[i] = m_ueApps[i]->TrueDecisionScore();
        }

        std::vector<uint32_t> grants;
        if (m_method == "oracle")
        {
            grants = RankTop(trueScores, m_grantBudget);
        }
        else
        {
            grants = RankTop(decisionScores, m_grantBudget);
        }
        const auto oracle = RankTop(trueScores, m_grantBudget);
        double selectedTrueScore = 0.0;
        double oracleScore = 0.0;
        for (uint32_t ue : grants)
        {
            selectedTrueScore += trueScores[ue];
            EpiSyncHeader header;
            header.m_type = MessageType::GRANT;
            header.m_ueId = ue;
            header.m_epoch = m_epoch;
            header.m_timestampNs = Simulator::Now().GetNanoSeconds();
            m_socket->SendTo(MakeWirePacket(header, kControlPacketBytes),
                             0,
                             InetSocketAddress(m_ueAddresses[ue], kUePort));
            ++m_controlTxPackets;
            // Predict the two oldest queued tasks served by this grant.  If
            // the grant or task packets are lost, the next report creates a
            // genuine innovation that the E-process can detect.
            m_beliefs[ue].mean = std::max(0.0, m_beliefs[ue].mean - 2.0);
            m_beliefs[ue].reportedUrgent =
                m_beliefs[ue].reportedUrgent > 2 ? m_beliefs[ue].reportedUrgent - 2 : 0;
        }
        for (uint32_t ue : oracle)
        {
            oracleScore += trueScores[ue];
        }
        const double regret = std::max(0.0, oracleScore - selectedTrueScore);
        m_totalRegret += regret;

        uint32_t fresh = std::count(m_reportFresh.begin(), m_reportFresh.end(), true);
        m_epochCsv << m_epoch << ',' << std::fixed << std::setprecision(6)
                   << Simulator::Now().GetSeconds() << ',' << m_method << ",\""
                   << Join(m_currentQueries) << "\",\"" << Join(grants) << "\"," << fresh << ','
                   << (m_gateAlarmed ? 1 : 0) << ',' << (m_epochReserved ? 1 : 0) << ','
                   << oracleScore << ',' << selectedTrueScore << ',' << regret << '\n';
    }

    static std::string Join(const std::vector<uint32_t>& values)
    {
        std::ostringstream stream;
        for (size_t i = 0; i < values.size(); ++i)
        {
            if (i > 0)
            {
                stream << ';';
            }
            stream << values[i];
        }
        return stream.str();
    }

    void HandleRead(Ptr<Socket> socket)
    {
        Address from;
        while (Ptr<Packet> packet = socket->RecvFrom(from))
        {
            EpiSyncHeader header;
            if (packet->RemoveHeader(header) != kWireHeaderBytes ||
                header.m_ueId >= m_beliefs.size())
            {
                continue;
            }
            if (header.m_type == MessageType::REPORT)
            {
                ++m_controlRxPackets;
                const uint64_t key = QueryKey(header.m_epoch, header.m_ueId);
                auto pending = m_pendingQueries.find(key);
                if (pending != m_pendingQueries.end())
                {
                    if (pending->second.timeout.IsPending())
                    {
                        Simulator::Cancel(pending->second.timeout);
                    }
                    ResolveQueryOutcome(header.m_ueId, false);
                    m_pendingQueries.erase(pending);
                }
                else
                {
                    ++m_lateReports;
                }
                const double rttMs =
                    (Simulator::Now().GetNanoSeconds() - header.m_timestampNs) / 1e6;
                m_reportRttMs.push_back(rttMs);
                Belief& belief = m_beliefs[header.m_ueId];
                const double innovation = static_cast<double>(header.m_queue) - belief.mean;
                const double rawNis =
                    innovation * innovation / std::max(1e-9, belief.variance + 0.05);
                UpdateEGate(rawNis);
                belief.mean = header.m_queue;
                belief.reportedUrgent = header.m_urgent;
                belief.variance = 0.05;
                belief.age = 0;
                belief.reportEpoch = header.m_epoch;
                if (header.m_epoch == m_epoch)
                {
                    m_reportFresh[header.m_ueId] = true;
                }
            }
            else if (header.m_type == MessageType::TASK)
            {
                ++m_taskRx;
                const uint64_t nowNs = Simulator::Now().GetNanoSeconds();
                const double delayMs = (nowNs - header.m_timestampNs) / 1e6;
                m_taskDelayMs.push_back(delayMs);
                if (nowNs <= header.m_deadlineNs)
                {
                    ++m_taskOnTime;
                }
                else
                {
                    ++m_taskLate;
                }
            }
        }
    }

    std::string m_method;
    std::vector<Ipv4Address> m_ueAddresses;
    std::vector<Ptr<TaskUeApplication>> m_ueApps;
    std::vector<Belief> m_beliefs;
    std::vector<bool> m_reportFresh;
    std::vector<double> m_missingEwma;
    std::vector<uint32_t> m_currentQueries;
    std::map<uint64_t, PendingQuery> m_pendingQueries;
    Ptr<Socket> m_socket;
    EventId m_epochEvent;
    EventId m_decisionEvent;
    Time m_epochDuration;
    Time m_queryStop;
    std::ofstream m_epochCsv;
    uint32_t m_queryBudget{3};
    uint32_t m_grantBudget{2};
    uint32_t m_epoch{0};
    uint32_t m_rrCursor{0};
    uint32_t m_reservedEpochs{0};
    uint32_t m_maxGateObservations{1};
    uint32_t m_maxMissingObservations{1};
    uint32_t m_gateCalibrationObservations{0};
    uint32_t m_gateOnlineObservations{0};
    uint32_t m_gateAlarmEpoch{0};
    uint32_t m_missingObservations{0};
    uint32_t m_queryTimeouts{0};
    uint32_t m_lateReports{0};
    bool m_epochReserved{false};
    bool m_gateAlarmed{false};
    double m_gateCalibrationNis{0.0};
    double m_gateScaleUpper{1.0};
    double m_gateMaxLogE{0.0};
    double m_queueCurrentLogE{0.0};
    double m_missingCurrentLogE{0.0};
    double m_missingMaxLogE{0.0};
    double m_jointMaxLogE{0.0};
    const std::vector<double> m_rhoGrid{1.02, 1.05, 1.10, 1.20, 1.50, 2.00};
    const std::vector<double> m_missingQGrid{0.05, 0.10, 0.20, 0.40, 0.70};
    std::vector<double> m_logEComponents;
    std::vector<double> m_logMissingComponents;
    uint64_t m_controlTxPackets{0};
    uint64_t m_controlRxPackets{0};
    uint64_t m_taskRx{0};
    uint64_t m_taskOnTime{0};
    uint64_t m_taskLate{0};
    double m_totalRegret{0.0};
    std::vector<double> m_reportRttMs;
    std::vector<double> m_taskDelayMs;
};

void
MoveSelectedUes(NodeContainer terminals)
{
    for (uint32_t i = 0; i < terminals.GetN(); ++i)
    {
        if (i % 2 == 0)
        {
            Ptr<MobilityModel> mobility = terminals.Get(i)->GetObject<MobilityModel>();
            Vector position = mobility->GetPosition();
            position.x += 70.0;
            position.y += 70.0;
            mobility->SetPosition(position);
        }
    }
}

void
WriteSummary(const std::string& path,
             const std::string& method,
             const std::string& workload,
             uint64_t seed,
             uint32_t ueCount,
             uint32_t queryBudget,
             uint32_t grantBudget,
             double activeSeconds,
             const Ptr<ControllerApplication>& controller,
             const std::vector<Ptr<TaskUeApplication>>& ueApps,
             uint64_t flowTx,
             uint64_t flowRx,
             uint64_t flowLost)
{
    uint64_t generated = 0;
    uint64_t expired = 0;
    uint64_t unfinished = 0;
    uint64_t taskTx = 0;
    uint64_t reportTx = 0;
    for (const auto& ue : ueApps)
    {
        generated += ue->Generated();
        expired += ue->Expired();
        unfinished += ue->Unfinished();
        taskTx += ue->TaskTx();
        reportTx += ue->ReportTx();
    }
    const uint64_t missed = expired + unfinished + controller->TaskLate();
    const double missRate = generated > 0 ? static_cast<double>(missed) / generated : 0.0;
    const double goodput = activeSeconds > 0 ? controller->TaskOnTime() / activeSeconds : 0.0;
    const double flowLoss = flowTx > 0 ? static_cast<double>(flowLost) / flowTx : 0.0;
    const uint64_t controllerControlTx = controller->ControlTxPackets();
    const uint64_t telemetryTx = controllerControlTx + reportTx;
    const uint64_t applicationTx = telemetryTx + taskTx;
    const bool packetCountReconciled = applicationTx == flowTx;

    std::ofstream out(path, std::ofstream::out | std::ofstream::trunc);
    NS_ABORT_MSG_IF(!out.is_open(), "Cannot open summary CSV " << path);
    out << "method,workload,seed,ue_count,query_budget,grant_budget,epochs,"
           "controller_control_tx_packets,report_tx_packets,control_tx_packets,"
           "control_rx_packets,control_tx_bytes,control_rx_bytes,"
           "generated,task_tx,task_rx,task_ontime,task_late,task_expired,task_unfinished,"
           "deadline_miss_rate,task_goodput_per_s,mean_report_rtt_ms,p95_report_rtt_ms,"
           "mean_task_delay_ms,p95_task_delay_ms,mean_decision_regret,"
           "gate_alarmed,gate_alarm_epoch,gate_online_observations,"
           "gate_scale_upper,gate_max_log_e,missing_observations,query_timeouts,"
           "late_reports,missing_max_log_e,joint_max_log_e,reserve_rate,"
           "task_tx_bytes,application_tx_packets,packet_count_reconciled,"
           "flow_tx_packets,flow_rx_packets,flow_lost_packets,flow_loss_rate\n";
    out << method << ',' << workload << ',' << seed << ',' << ueCount << ',' << queryBudget << ','
        << grantBudget << ',' << controller->Epochs() << ',' << controllerControlTx << ','
        << reportTx << ',' << telemetryTx << ',' << controller->ControlRxPackets() << ','
        << telemetryTx * kControlPacketBytes << ','
        << controller->ControlRxPackets() * kControlPacketBytes << ',' << generated << ',' << taskTx
        << ',' << controller->TaskRx() << ',' << controller->TaskOnTime() << ','
        << controller->TaskLate() << ',' << expired << ',' << unfinished << ',' << std::fixed
        << std::setprecision(8) << missRate << ',' << goodput << ','
        << controller->MeanReportRttMs() << ',' << controller->P95ReportRttMs() << ','
        << controller->MeanTaskDelayMs() << ',' << controller->P95TaskDelayMs() << ','
        << controller->MeanRegret() << ',' << (controller->Alarmed() ? 1 : 0) << ','
        << controller->AlarmEpoch() << ',' << controller->GateObservations() << ','
        << controller->GateScaleUpper() << ',' << controller->GateMaxLogE() << ','
        << controller->MissingObservations() << ',' << controller->QueryTimeouts() << ','
        << controller->LateReports() << ',' << controller->MissingMaxLogE() << ','
        << controller->JointMaxLogE() << ',' << controller->ReserveRate() << ','
        << taskTx * kTaskPacketBytes << ',' << applicationTx << ','
        << (packetCountReconciled ? 1 : 0) << ',' << flowTx << ',' << flowRx << ',' << flowLost << ','
        << flowLoss << '\n';
}

} // namespace

int
main(int argc, char* argv[])
{
    std::string method = "episync";
    std::string workload = "nominal";
    std::string summaryCsv = "episync-summary.csv";
    std::string epochCsv = "episync-epochs.csv";
    uint64_t seed = 10101;
    uint32_t ueCount = 12;
    uint32_t queryBudget = 3;
    uint32_t grantBudget = 2;
    double simSeconds = 2.0;
    double appStartSeconds = 0.20;
    double frequency = 4.0e9;
    double bandwidth = 20.0e6;
    uint16_t numerology = 2;

    CommandLine cmd(__FILE__);
    cmd.AddValue("method",
                 "episync_joint|delivery_voi|episync|voi|fixed|rr|aoi|uncertainty|efe|oracle",
                 method);
    cmd.AddValue("workload", "nominal|load_shift|radio_shift|mixed", workload);
    cmd.AddValue("seed", "Method-independent experiment seed", seed);
    cmd.AddValue("ueCount", "Number of UEs", ueCount);
    cmd.AddValue("queryBudget", "UE reports requested per 20 ms epoch", queryBudget);
    cmd.AddValue("grantBudget", "UE grants per 20 ms epoch", grantBudget);
    cmd.AddValue("simSeconds", "Simulation duration", simSeconds);
    cmd.AddValue("appStartSeconds", "Application start after NR attach", appStartSeconds);
    cmd.AddValue("summaryCsv", "Per-run summary CSV", summaryCsv);
    cmd.AddValue("epochCsv", "Per-epoch trace CSV", epochCsv);
    cmd.Parse(argc, argv);

    const std::vector<std::string> methods{"episync_joint",
                                           "delivery_voi",
                                           "episync",
                                           "voi",
                                           "fixed",
                                           "rr",
                                           "aoi",
                                           "uncertainty",
                                           "efe",
                                           "oracle"};
    NS_ABORT_MSG_IF(std::find(methods.begin(), methods.end(), method) == methods.end(),
                    "Unknown method " << method);
    const std::vector<std::string> workloads{"nominal", "load_shift", "radio_shift", "mixed"};
    NS_ABORT_MSG_IF(std::find(workloads.begin(), workloads.end(), workload) == workloads.end(),
                    "Unknown workload " << workload);
    NS_ABORT_MSG_IF(ueCount < 2 || queryBudget == 0 || grantBudget == 0,
                    "Need >=2 UEs and positive budgets");

    const bool loadShift = workload == "load_shift" || workload == "mixed";
    const bool radioShift = workload == "radio_shift" || workload == "mixed";
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(1);
    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(999999999));

    GridScenarioHelper grid;
    grid.SetRows(1);
    grid.SetColumns(1);
    grid.SetHorizontalBsDistance(20.0);
    grid.SetVerticalBsDistance(20.0);
    grid.SetBsHeight(10.0);
    grid.SetUtHeight(1.5);
    grid.SetSectorization(GridScenarioHelper::SINGLE);
    grid.SetBsNumber(1);
    grid.SetUtNumber(ueCount);
    grid.SetScenarioHeight(80.0);
    grid.SetScenarioLength(80.0);
    grid.CreateScenario();

    Ptr<NrPointToPointEpcHelper> epc = CreateObject<NrPointToPointEpcHelper>();
    Ptr<IdealBeamformingHelper> beamforming = CreateObject<IdealBeamformingHelper>();
    Ptr<NrHelper> nr = CreateObject<NrHelper>();
    nr->SetBeamformingHelper(beamforming);
    nr->SetEpcHelper(epc);
    beamforming->SetAttribute("BeamformingMethod",
                              TypeIdValue(DirectPathBeamforming::GetTypeId()));
    epc->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(1)));

    nr->SetUeAntennaAttribute("NumRows", UintegerValue(2));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(2));
    nr->SetUeAntennaAttribute("AntennaElement",
                              PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(4));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(4));
    nr->SetGnbAntennaAttribute("AntennaElement",
                               PointerValue(CreateObject<IsotropicAntennaModel>()));

    CcBwpCreator creator;
    CcBwpCreator::SimpleOperationBandConf bandConf(frequency, bandwidth, 1);
    OperationBandInfo band = creator.CreateOperationBandContiguousCc(bandConf);
    Ptr<NrChannelHelper> channel = CreateObject<NrChannelHelper>();
    channel->ConfigureFactories("UMi", "Default", "ThreeGpp");
    channel->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(0)));
    channel->SetPathlossAttribute("ShadowingEnabled", BooleanValue(radioShift));
    channel->AssignChannelsToBands({band});
    BandwidthPartInfoPtrVector bwps = CcBwpCreator::GetAllBwps({band});

    NetDeviceContainer gnbDevices = nr->InstallGnbDevice(grid.GetBaseStations(), bwps);
    NetDeviceContainer ueDevices = nr->InstallUeDevice(grid.GetUserTerminals(), bwps);
    nr->AssignStreams({.scenario = &grid, .gnbDevs = gnbDevices, .ueDevs = ueDevices});
    NrHelper::GetGnbPhy(gnbDevices.Get(0), 0)
        ->SetAttribute("Numerology", UintegerValue(numerology));
    NrHelper::GetGnbPhy(gnbDevices.Get(0), 0)->SetAttribute("TxPower", DoubleValue(30.0));

    auto [remoteHost, remoteHostAddress] =
        epc->SetupRemoteHost("10Gb/s", 2500, MilliSeconds(1));
    InternetStackHelper internet;
    internet.Install(grid.GetUserTerminals());
    Ipv4InterfaceContainer ueInterfaces = epc->AssignUeIpv4Address(ueDevices);
    nr->AttachToClosestGnb(ueDevices, gnbDevices);

    std::vector<Ipv4Address> ueAddresses;
    std::vector<Ptr<TaskUeApplication>> ueApps;
    ApplicationContainer applications;
    const Time appStart = Seconds(appStartSeconds);
    const Time simStop = Seconds(simSeconds);
    const Time generationStop = simStop - MilliSeconds(100);
    const Time shiftTime = appStart + (simStop - appStart) / 2;
    if (radioShift)
    {
        Simulator::Schedule(shiftTime, &MoveSelectedUes, grid.GetUserTerminals());
    }
    for (uint32_t i = 0; i < ueCount; ++i)
    {
        Ptr<TaskUeApplication> app = CreateObject<TaskUeApplication>();
        app->Configure(i,
                       remoteHostAddress,
                       1000 + i,
                       loadShift,
                       shiftTime,
                       generationStop);
        grid.GetUserTerminals().Get(i)->AddApplication(app);
        app->SetStartTime(appStart);
        app->SetStopTime(simStop);
        applications.Add(app);
        ueApps.push_back(app);
        ueAddresses.push_back(ueInterfaces.GetAddress(i));
    }

    Ptr<ControllerApplication> controller = CreateObject<ControllerApplication>();
    const Time controllerStart = appStart + MilliSeconds(20);
    const Time queryStop = simStop - MilliSeconds(60);
    const uint32_t totalGateObservations = static_cast<uint32_t>(
        std::ceil((queryStop - controllerStart).GetSeconds() / 0.020) * queryBudget);
    const uint32_t onlineGateObservations =
        totalGateObservations > 30 ? totalGateObservations - 30 : 1;
    controller->Configure(method,
                          ueAddresses,
                          ueApps,
                          queryBudget,
                          grantBudget,
                          MilliSeconds(20),
                          queryStop,
                          onlineGateObservations,
                          epochCsv);
    remoteHost->AddApplication(controller);
    controller->SetStartTime(controllerStart);
    controller->SetStopTime(simStop);
    applications.Add(controller);

    FlowMonitorHelper flowHelper;
    NodeContainer endpoints;
    endpoints.Add(remoteHost);
    endpoints.Add(grid.GetUserTerminals());
    Ptr<FlowMonitor> monitor = flowHelper.Install(endpoints);

    Simulator::Stop(simStop);
    Simulator::Run();
    monitor->CheckForLostPackets();
    uint64_t flowTx = 0;
    uint64_t flowRx = 0;
    uint64_t flowLost = 0;
    for (const auto& [flowId, stats] : monitor->GetFlowStats())
    {
        (void)flowId;
        flowTx += stats.txPackets;
        flowRx += stats.rxPackets;
        flowLost += stats.lostPackets;
    }
    flowLost = std::max<uint64_t>(flowLost, flowTx - flowRx);

    WriteSummary(summaryCsv,
                 method,
                 workload,
                 seed,
                 ueCount,
                 queryBudget,
                 grantBudget,
                 simSeconds - appStartSeconds,
                 controller,
                 ueApps,
                 flowTx,
                 flowRx,
                 flowLost);
    Simulator::Destroy();
    std::cout << "EpiSync NR closed loop complete: " << summaryCsv << std::endl;
    return 0;
}
