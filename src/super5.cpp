#include "muscle.h"
#include "super4.h"
#include "sequence.h"
#include "multisequence.h"
#include "usorter.h"
#include "upgma5.h"
#include "pprog.h"
#include "derep.h"
#include "uclust.h"
#include "super5.h"
#include <algorithm>

void CharVecToStr(const vector<char> &Vec, string &Str)
	{
	Str.clear();
	for (uint i = 0; i < SIZE(Vec); ++i)
		Str += Vec[i];
	}

void Super5::SetOpts()
	{
	m_MinEAPass1 = (float) optd(super5_minea1, DEFAULT_MIN_EA_SUPER5_PASS1);
	}

void Super5::ClearTreesAndMSAs()
	{
	m_GuideTree_None.Clear();
	m_GuideTree_ABC.Clear();
	m_GuideTree_ACB.Clear();
	m_GuideTree_BCA.Clear();

	m_FinalMSA_None.Clear();
	m_FinalMSA_ABC.Clear();
	m_FinalMSA_ACB.Clear();
	m_FinalMSA_BCA.Clear();
	}

void Super5::ClusterLargeScale()
	{
	MultiSequence CoreSeqs;
	vector<uint> CoreIndexes, FragIndexes;
	const uint FragFloor = DomainLengthPolicy::FragmentFloor(*m_UniqueSeqs);
	for (uint i = 0; i < m_UniqueSeqs->GetSeqCount(); ++i)
		{
		if (m_UniqueSeqs->GetSeqLength(i) < FragFloor)
			FragIndexes.push_back(i);
		else
			{
			CoreIndexes.push_back(i);
			CoreSeqs.AddSequence(m_UniqueSeqs->GetSequence(i), false);
			}
		}
	const bool Whole = CoreSeqs.GetSeqCount() < 256 || (FragIndexes.empty() && !m_S4.m_MillionScale);
	m_S4.m_DomainPolicy = m_U.m_DomainPolicy =
	  DomainLengthPolicy::AnalyzeLargeScale(Whole ? *m_UniqueSeqs : CoreSeqs);
	if (Whole)
		m_U.Run(*m_UniqueSeqs, m_MinEAPass1);
	else
		{
		// Rank the core exactly as a standalone UClust run, keeping the word
		// index and all membership/path arrays in the original unique index space.
		vector<uint> Order;
		CoreSeqs.GetLengthOrder(Order);
		for (uint &i : Order) i = CoreIndexes[i];
		// A median-scale domain can cover at least half of every longer
		// row in the central 80% when P90 <= 2*P10. Test actual overlaps
		// on the unsplit input before choosing the backbone representatives.
		m_S4.m_OverlapClusters = m_S4.m_MillionScale && g_Alpha == ALPHA_Amino &&
		  !Mega::m_Loaded && !optset_super5_minea1 && !m_U.m_DomainPolicy.HasWideCore();
		if (m_S4.m_OverlapClusters)
			return m_U.RunOverlaps(*m_UniqueSeqs, m_MinEAPass1, Order, FragIndexes);
		if (m_S4.m_MillionScale && Order.size() >= 32768)
			m_U.RunStrided(*m_UniqueSeqs, m_MinEAPass1, Order);
		else
			m_U.Run(*m_UniqueSeqs, m_MinEAPass1, &Order);
		if (!FragIndexes.empty())
			m_U.ClusterFragments(FragIndexes);
		}
	if (m_U.m_MillionScale && g_Alpha == ALPHA_Amino && !Mega::m_Loaded)
		m_U.RefineMemberPaths();
	}

void Super5::MakeCentroidSeqs(MultiSequence &InputSeqs)
	{
	m_InputSeqs = &InputSeqs;
	m_UniqueSeqs = new MultiSequence;
	m_CentroidSeqs = new MultiSequence;

	m_D.Run(*m_InputSeqs);
	m_D.Validate();
	m_D.GetUniqueSeqs(*m_UniqueSeqs);
	SetDupeVecs();

	const uint UniqueCount = m_UniqueSeqs->GetSeqCount();
	const uint MillionScaleMinSeqs = optd(millionscale_min_seqs, DEFAULT_MILLION_SCALE_MIN_SEQS);
	m_S4.m_UniqueSeqCount = UniqueCount;
	m_S4.m_OverlapClusters = false;
	m_S4.m_LargeScale = UniqueCount >= optd(largescale_min_seqs, 25000u);
	m_S4.m_MillionScale = m_S4.m_LargeScale && UniqueCount >= MillionScaleMinSeqs;
	m_U.m_MillionScale = m_S4.m_MillionScale;
	if (m_S4.m_LargeScale)
		ClusterLargeScale();
	else
		{
		const auto InputPolicy = DomainLengthPolicy::Analyze(InputSeqs, m_S4.m_SuperfamMode);
		m_U.m_DomainPolicy = {};
		if (m_S4.m_SuperfamMode && UniqueCount >= 256 && InputPolicy.IsActive())
			m_U.m_DomainPolicy = InputPolicy.WithMedian(DomainLengthPolicy::MedianLength(*m_UniqueSeqs));
		m_U.Run(*m_UniqueSeqs, m_MinEAPass1);
		m_S4.m_DomainPolicy = m_U.m_CentroidSeqIndexes.size() < 96 ? InputPolicy.Disabled() : InputPolicy;
		}
	m_U.GetCentroidSeqs(*m_CentroidSeqs);
	SetCentroidVecs();
	SetCentroidSeqsVecs();
	ValidateVecs();
	}

void Super5::RunCentroids(MultiSequence &InputSeqs, TREEPERM Perm)
	{
	const uint CoarseCap = (uint) optd(paircount, DEFAULT_MAX_COARSE_SEQS);
	m_S4.m_SuperfamMode = InputSeqs.GetSeqCount() > CoarseCap;
	MakeCentroidSeqs(InputSeqs);
	m_S4.Run(*m_CentroidSeqs, Perm);
	}

void Super5::Run(MultiSequence &InputSeqs, TREEPERM Perm)
	{
	RunCentroids(InputSeqs, Perm);

	if (Perm != TP_All)
		{
		m_CentroidMSA = &m_S4.m_FinalMSA;
		SetCentroidMSAVecs();
		AlignMembers();
		AlignDupes();
		m_FinalMSA = m_ExtendedMSA;
		SortMSA(*m_FinalMSA);
		return;
		}

	m_CentroidMSA = &m_S4.m_FinalMSA_None;
	SetCentroidMSAVecs();
	AlignMembers();
	AlignDupes();
	m_FinalMSA_None.Copy(*m_ExtendedMSA);
	SortMSA(m_FinalMSA_None);

	m_CentroidMSA = &m_S4.m_FinalMSA_ABC;
	SetCentroidMSAVecs();
	AlignMembers();
	AlignDupes();
	m_FinalMSA_ABC.Copy(*m_ExtendedMSA);
	SortMSA(m_FinalMSA_ABC);

	m_CentroidMSA = &m_S4.m_FinalMSA_ACB;
	SetCentroidMSAVecs();
	AlignMembers();
	AlignDupes();
	m_FinalMSA_ACB.Copy(*m_ExtendedMSA);
	SortMSA(m_FinalMSA_ACB);

	m_CentroidMSA = &m_S4.m_FinalMSA_BCA;
	SetCentroidMSAVecs();
	AlignMembers();
	AlignDupes();
	m_FinalMSA_BCA.Copy(*m_ExtendedMSA);
	SortMSA(m_FinalMSA_BCA);
	}

void Super5::SetCentroidMSAVecs()
	{
	m_CentroidMSASeqIndexToGSI.clear();
	m_GSIToCentroidMSASeqIndex.clear();

	const uint CentroidSeqCount = SIZE(m_CentroidGSIs);
	const uint CentroidMSASeqCount = m_CentroidMSA->GetSeqCount();
	asserta(CentroidSeqCount == CentroidMSASeqCount);

	const uint GlobalSeqCount = GetGlobalMSSeqCount();
	m_GSIToCentroidMSASeqIndex.resize(GlobalSeqCount, UINT_MAX);
	m_CentroidMSASeqIndexToGSI.clear();

	for (uint CentroidMSASeqIndex = 0; CentroidMSASeqIndex < CentroidSeqCount;
	  ++CentroidMSASeqIndex)
		{
		const Sequence *Seq = m_CentroidMSA->GetSequence(CentroidMSASeqIndex);
		uint GSI = GetSeqGSI(*Seq);
		asserta(GSI < GlobalSeqCount);
		if (m_GSIToCentroidMSASeqIndex[GSI] != UINT_MAX)
			Die("Super5::SetCentroidMSAVecs() GSI=%u found twice (%u,%u)",
			  GSI, m_GSIToCentroidMSASeqIndex[GSI],
			  CentroidMSASeqIndex);
		m_GSIToCentroidMSASeqIndex[GSI] = CentroidMSASeqIndex;
		m_CentroidMSASeqIndexToGSI.push_back(GSI);
		}
	}

void Super5::SetCentroidSeqsVecs()
	{
	m_CentroidSeqsSeqIndexToGSI.clear();
	m_GSIToCentroidSeqsSeqIndex.clear();

	const uint CentroidSeqCount = SIZE(m_CentroidGSIs);
	const uint CentroidSeqSeqCount = m_CentroidSeqs->GetSeqCount();
	asserta(CentroidSeqCount == CentroidSeqSeqCount);

	const uint GlobalSeqCount = GetGlobalMSSeqCount();
	m_GSIToCentroidSeqsSeqIndex.resize(GlobalSeqCount, UINT_MAX);
	m_CentroidSeqsSeqIndexToGSI.clear();

	for (uint CentroidSeqSeqIndex = 0; CentroidSeqSeqIndex < CentroidSeqCount;
	  ++CentroidSeqSeqIndex)
		{
		const Sequence *Seq = m_CentroidSeqs->GetSequence(CentroidSeqSeqIndex);
		uint GSI = GetSeqGSI(*Seq);
		asserta(GSI < GlobalSeqCount);
		asserta(m_GSIToCentroidSeqsSeqIndex[GSI] == UINT_MAX);
		m_GSIToCentroidSeqsSeqIndex[GSI] = CentroidSeqSeqIndex;
		m_CentroidSeqsSeqIndexToGSI.push_back(GSI);
		}
	}

void Super5::SetDupeVecs()
	{
	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	m_DupeGSIs.clear();
	m_DupeRepGSIs.clear();
	m_IsDupe.clear();
	m_DupeRepGSIToMemberGSIs.clear();
	m_DupeRepGSIToMemberGSIs.resize(InputSeqCount);

	m_D.GetDupeGSIs(
	  m_DupeGSIs,
	  m_DupeRepGSIs);

	m_IsDupe.resize(InputSeqCount, false);
	m_GSIToDupeRepGSI.assign(InputSeqCount, UINT_MAX);
	const uint DupeCount = SIZE(m_DupeGSIs);
	for (uint i = 0; i < DupeCount; ++i)
		{
		uint GSI = m_DupeGSIs[i];
		uint DupeRepGSI = m_DupeRepGSIs[i];
		asserta(GSI < InputSeqCount);
		asserta(m_IsDupe[GSI] == false);
		m_IsDupe[GSI] = true;
		m_GSIToDupeRepGSI[GSI] = DupeRepGSI;
		m_DupeRepGSIToMemberGSIs[DupeRepGSI].push_back(GSI);
		}
	}

void Super5::SetCentroidVecs()
	{
	const uint InputSeqCount = m_InputSeqs->GetSeqCount();

	m_CentroidGSIs.clear();
	m_MemberGSIs.clear();
	m_MemberCentroidGSIs.clear();

	m_GSIToCentroidGSI.clear();
	m_GSIToCentroidGSI.resize(InputSeqCount, UINT_MAX);

	m_CentroidGSIToMemberGSIs.clear();
	m_CentroidGSIToMemberGSIs.resize(InputSeqCount);

	m_U.GetGSIs(m_CentroidGSIs,
	  m_MemberGSIs, m_MemberCentroidGSIs,
	  m_GSIToMemberCentroidPath);

	m_IsCentroid.clear();
	m_IsMember.clear();

	m_IsCentroid.resize(InputSeqCount, false);
	m_IsMember.resize(InputSeqCount, false);

	const uint GSICount = GetGlobalMSSeqCount();
	m_GSIToMemberCount.resize(GSICount, 0);

	const uint CentroidCount = SIZE(m_CentroidGSIs);
	for (uint i = 0; i < CentroidCount; ++i)
		{
		uint CentroidGSI = m_CentroidGSIs[i];
		asserta(CentroidGSI < InputSeqCount);
		asserta(!m_IsDupe[CentroidGSI]);
		asserta(!m_IsCentroid[CentroidGSI]);
		m_IsCentroid[CentroidGSI] = true;
		}

	const uint MemberCount = SIZE(m_MemberGSIs);
	asserta(SIZE(m_MemberCentroidGSIs) == MemberCount);
	for (uint i = 0; i < MemberCount; ++i)
		{
		uint MemberGSI = m_MemberGSIs[i];
		uint MemberCentroidGSI = m_MemberCentroidGSIs[i];

		asserta(MemberGSI < GSICount);
		asserta(MemberCentroidGSI < GSICount);
		asserta(m_IsCentroid[MemberCentroidGSI]);

		bool IsDupe = m_IsDupe[MemberGSI];
		bool IsMember = m_IsMember[MemberGSI];
		bool IsCentroid = m_IsCentroid[MemberGSI];
		
		if (IsDupe || IsMember || IsCentroid)
			Die("Super5::SetCentroidVecs(), MemberGSI=%u dupe=%c mem=%c cent=%c",
			   MemberGSI, tof(IsDupe), tof(IsMember), tof(IsCentroid));

		asserta(!IsDupe);
		asserta(!IsMember);
		asserta(!IsCentroid);

		m_IsMember[MemberGSI] = true;
		m_GSIToCentroidGSI[MemberGSI] = MemberCentroidGSI;
		m_CentroidGSIToMemberGSIs[MemberCentroidGSI].push_back(MemberGSI);
		m_GSIToMemberCount[MemberCentroidGSI] += 1;
		}
	}

void Super5::LogClusters() const
	{
	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	asserta(SIZE(m_IsDupe) == InputSeqCount);
	asserta(SIZE(m_IsCentroid) == InputSeqCount);
	asserta(SIZE(m_IsMember) == InputSeqCount);
	asserta(SIZE(m_GSIToCentroidSeqsSeqIndex) == InputSeqCount);
	asserta(SIZE(m_GSIToCentroidMSASeqIndex) == InputSeqCount);
	asserta(SIZE(m_GSIToMemberCount) == InputSeqCount);

	Log("%5.5s", "GSI");
	Log("  %3.3s", "Cat");
	Log("  %5.5s", "CSSI");
	Log("  %5.5s", "CMSI");
	Log("  %5.5s", "MbCt");
	Log("  %5.5s", "Cent");
	Log("\n");

	for (uint GSI = 0; GSI < InputSeqCount; ++GSI)
		{
		string Label;
		GetLabelByGSI(GSI, Label);
		bool Dupe = m_IsDupe[GSI];
		bool Centroid = m_IsCentroid[GSI];
		bool Member = m_IsMember[GSI];
		const char *Cat = "Error";
		if (Dupe)
			Cat = "Dup";
		else if (Centroid)
			Cat = "Cnt";
		else if (Member)
			Cat = "Mem";
		else
			asserta(false);

		uint CentroidSeqsSeqIndex = m_GSIToCentroidSeqsSeqIndex[GSI];
		uint CentroidMSASeqIndex = m_GSIToCentroidMSASeqIndex[GSI];
		uint MemberCount = m_GSIToMemberCount[GSI];
		uint CentroidGSI = m_GSIToCentroidGSI[GSI];
		string CentroidLabel = "";
		if (CentroidGSI != UINT_MAX)
			GetLabelByGSI(CentroidGSI, CentroidLabel);

		Log("%5u", GSI);
		Log("  %3.3s", Cat);

		if (CentroidSeqsSeqIndex == UINT_MAX)
			Log("  %5.5s", "*");
		else
			Log("  %5u", CentroidSeqsSeqIndex);

		if (CentroidMSASeqIndex == UINT_MAX)
			Log("  %5.5s", "*");
		else
			Log("  %5u", CentroidMSASeqIndex);

		Log("  %5u", MemberCount);

		if (CentroidGSI == UINT_MAX)
			Log("  %5.5s", "*");
		else
			Log("  %5u", CentroidGSI);

		Log("  >%s", Label.c_str());
		if (CentroidLabel != "")
			Log("  >> %s", CentroidLabel.c_str());

		const vector<uint> &Members = m_CentroidGSIToMemberGSIs[GSI];
		const uint M = SIZE(Members);
		for (uint m = 0; m < min(M, 4u); ++m)
			Log(" <%u>", Members[m]);
		if (M > 4)
			Log(" ...");

		const vector<uint> &DupeMembers = m_DupeRepGSIToMemberGSIs[GSI];
		const uint DM = SIZE(DupeMembers);
		for (uint m = 0; m < min(DM, 4u); ++m)
			Log(" =%u", DupeMembers[m]);
		if (DM > 4)
			Log(" ...");

		Log("\n");
		}
	}

void Super5::ValidateVecs() const
	{
	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	asserta(SIZE(m_IsDupe) == InputSeqCount);
	asserta(SIZE(m_IsCentroid) == InputSeqCount);
	asserta(SIZE(m_IsMember) == InputSeqCount);

	for (uint i = 0; i < InputSeqCount; ++i)
		{
		bool Dupe = m_IsDupe[i];
		bool Centroid = m_IsCentroid[i];
		bool Member = m_IsMember[i];
		int Sum = int(Dupe) + int(Centroid) + int(Member);
		if (Sum != 1)
			Die("Input seq %u dupe %c, centroid %c member %c",
			  i, tof(Dupe), tof(Centroid), tof(Member));
		}
	}

void Super5::InitMemberProjection(TransAln &TA) const
	{
	vector<TransAln::FreshRow> Rows;
	Rows.reserve(m_MemberGSIs.size());
	for (uint i = 0; i < m_MemberGSIs.size(); ++i)
		{
		const uint GSI = m_MemberGSIs[i];
		const uint MSAIndex = m_GSIToCentroidMSASeqIndex[m_MemberCentroidGSIs[i]];
		Rows.push_back({&GetGlobalInputSeqByIndex(GSI), MSAIndex, &m_GSIToMemberCentroidPath[GSI]});
		}
	TA.InitProjection(*m_CentroidMSA, std::move(Rows));
	// Keep the original alignment when the backbone fits in one cluster.
	// Otherwise require four unique rows per profile on average. With
	// a two-pass guide, require a projected member per profile as well.
	const uint Profiles = m_S4.m_ConsensusSeqs.GetSeqCount();
	if (m_S4.m_OverlapClusters ||
	  (!m_S4.m_MillionScale && g_Alpha == ALPHA_Amino && !Mega::m_Loaded &&
	   TA.GetMSACount() > m_S4.m_MaxClusterSize && Profiles <= m_S4.m_UniqueSeqCount/4 &&
	   (!m_S4.m_LargeScale || Profiles <= TA.GetFreshCount())))
		TA.RefineProjection(Profiles);
	}

void Super5::AlignMembers()
	{
	InitMemberProjection(m_TA);
	m_TA.MakeExtendedMSA();
	asserta(m_TA.m_ExtendedMSA != 0);
	m_ExtendedMSA = m_TA.m_ExtendedMSA;
	AssertSeqsEqInput(*m_ExtendedMSA);
	}

void Super5::AlignDupes()
	{
	const uint DupeCount = SIZE(m_DupeGSIs);
	asserta(SIZE(m_DupeRepGSIs) == DupeCount);
	if (DupeCount == 0)
		return;

	ProgressLog("Inserting %u dupes...", DupeCount);
	const uint GSICount = GetGSICount();
	vector<uint> GSIToExtendedSeqIndex(GSICount, UINT_MAX);
	asserta(m_ExtendedMSA != 0);
	const uint ExtendedSeqCount = m_ExtendedMSA->GetSeqCount();
	for (uint ExtendedSeqIndex = 0; ExtendedSeqIndex < ExtendedSeqCount;
	  ++ExtendedSeqIndex)
		{
		const Sequence *Seq = m_ExtendedMSA->GetSequence(ExtendedSeqIndex);
		uint GSI = GetSeqGSI(*Seq);
		asserta(GSI < GSICount);
		asserta(GSIToExtendedSeqIndex[GSI] == UINT_MAX);
		GSIToExtendedSeqIndex[GSI] = ExtendedSeqIndex;
		}

	for (uint i = 0; i < DupeCount; ++i)
		{
		uint DupeGSI = m_DupeGSIs[i];
		uint RepGSI = m_DupeRepGSIs[i];
		asserta(RepGSI < GSICount);
		uint RepExtendedSeqIndex = GSIToExtendedSeqIndex[RepGSI];
		asserta(RepExtendedSeqIndex < ExtendedSeqCount);
		const Sequence *Rep = m_ExtendedMSA->GetSequence(RepExtendedSeqIndex);
		Sequence *AlignedDupe = Rep->Clone();
		string Label;
		GetLabelByGSI(DupeGSI, Label);
		AlignedDupe->OverwriteLabel(Label);
		AlignedDupe->m_GSI = DupeGSI;
		m_ExtendedMSA->AddSequence(AlignedDupe, true);
		}
	ProgressLog(" done.\n");
	AssertSeqsEqInput(*m_ExtendedMSA);
	}

void Super5::SortMSA(MultiSequence &Aln)
	{
	if (opt(input_order))
		SortMSA_ByInputOrder(Aln);
	else
		{
		opt(tree_order);
		SortMSA_ByGuideTree(Aln);
		}
	}

void Super5::GetOutputGSIs(bool InputOrder, vector<uint> &GSIs) const
	{
	const uint N = m_InputSeqs->GetSeqCount();
	GSIs.clear();
	GSIs.reserve(N);
	if (InputOrder)
		for (uint i = 0; i < N; ++i) GSIs.push_back(i);
	else
		{
		auto append = [&](uint Rep)
			{
			GSIs.push_back(Rep);
			const auto &Dupes = m_DupeRepGSIToMemberGSIs[Rep];
			GSIs.insert(GSIs.end(), Dupes.begin(), Dupes.end());
			};
		for (uint Centroid : m_CentroidGSIs)
			{
			append(Centroid);
			for (uint Member : m_CentroidGSIToMemberGSIs[Centroid]) append(Member);
			}
		}
	asserta(GSIs.size() == N);
	vector<bool> Seen(N, false);
	for (uint GSI : GSIs)
		{
		asserta(GSI < N && !Seen[GSI]);
		Seen[GSI] = true;
		}
	}

void Super5::SortByGSIs(MultiSequence &Aln, bool InputOrder) const
	{
	const uint N = Aln.GetSeqCount();
	unordered_map<string, uint> Index;
	Index.reserve(size_t(N)*2);
	for (uint i = 0; i < N; ++i)
		{
		const string &Label = Aln.GetLabelStr(i);
		if (!Index.emplace(Label, i).second) Die("Duplicate label >%s", Label.c_str());
		}
	vector<uint> GSIs;
	GetOutputGSIs(InputOrder, GSIs);
	asserta(GSIs.size() == N);
	vector<const Sequence *> Sorted(N);
	vector<bool> Owners(N);
	for (uint i = 0; i < N; ++i)
		{
		const string &Label = m_InputSeqs->GetLabelStr(GSIs[i]);
		auto p = Index.find(Label);
		if (p == Index.end()) Die("Super5::SortMSA, missing >%s", Label.c_str());
		Sorted[i] = Aln.GetSequence(p->second);
		Owners[i] = Aln.m_Owners[p->second];
		}
	Aln.m_Seqs.swap(Sorted);
	Aln.m_Owners.swap(Owners);
	}

void Super5::SortMSA_ByGuideTree(MultiSequence &Aln)
	{
	SortByGSIs(Aln, false);
	}

void Super5::SortMSA_ByInputOrder(MultiSequence &Aln)
	{
	SortByGSIs(Aln, true);
	}

void Super5::WriteExtendedMFA(const string &FileName, const vector<uint> &Order, size_t BatchBytes)
	{
	asserta(BatchBytes >= 81 && BatchBytes <= 64u*1024*1024);
	SetCentroidMSAVecs();
	TransAln TA;
	InitMemberProjection(TA);
	vector<uint> Rows = m_GSIToCentroidMSASeqIndex;
	const uint Centroids = m_CentroidMSA->GetSeqCount();
	for (uint i = 0; i < m_MemberGSIs.size(); ++i)
		Rows[m_MemberGSIs[i]] = Centroids+i;
	auto row = [&](uint GSI)
		{ return Rows[m_IsDupe[GSI] ? m_GSIToDupeRepGSI[GSI] : GSI]; };

	FILE *f = CreateStdioFile(FileName);
	const uint Cols = TA.m_ExtendedMSAColCount;
	const size_t BodyBytes = size_t(Cols) + (size_t(Cols)+79)/80;
	const uint Threads = GetRequestedThreadCount();
	vector<size_t> Offsets;
	std::unique_ptr<char[]> Buffer;
	size_t Capacity = 0;
	auto reserve = [&](size_t bytes)
		{
		if (bytes <= Capacity) return;
		Buffer.reset();
		Capacity = min(BatchBytes, max(bytes, 2*Capacity));
		Buffer.reset(new char[Capacity]);
		};
	for (size_t start = 0; Cols && start < Order.size();)
		{
		Offsets.assign(1, 0);
		size_t end = start;
		while (end < Order.size() && end-start < 4096)
			{
			const char *Label = m_InputSeqs->GetLabel(Order[end]);
			const size_t Bytes = 2 + strlen(Label) + BodyBytes;
			if (Bytes > BatchBytes-Offsets.back()) break;
			Offsets.push_back(Offsets.back()+Bytes);
			++end;
			}
		if (end == start)
			{
			// Even a single wider-than-budget record is written in bounded slices.
			const uint GSI = Order[start++];
			const char *Label = m_InputSeqs->GetLabel(GSI);
			WriteStdioFile(f, ">", 1);
			WriteStdioFile64(f, Label, strlen(Label));
			WriteStdioFile(f, "\n", 1);
			const uint Slice = uint(BatchBytes/81)*80;
			for (uint first = 0; first < Cols;)
				{
				const uint count = min(Slice, Cols-first);
				const size_t bytes = count + (size_t(count)+79)/80;
				reserve(bytes);
				TA.RenderRow(row(GSI), first, count, Buffer.get(), true);
				WriteStdioFile(f, Buffer.get(), uint(bytes));
				first += count;
				}
			continue;
			}
		reserve(Offsets.back());
		const int Count = int(end-start);
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && Count > 1) schedule(static)
		for (int k = 0; k < Count; ++k)
			{
			const uint GSI = Order[start+k];
			char *dest = Buffer.get()+Offsets[k];
			const size_t labelSize = Offsets[k+1]-Offsets[k]-BodyBytes-2;
			*dest++ = '>';
			memcpy(dest, m_InputSeqs->GetLabel(GSI), labelSize);
			dest[labelSize] = '\n';
			TA.RenderRow(row(GSI), 0, Cols, dest+labelSize+1, true);
			}
		WriteStdioFile(f, Buffer.get(), uint(Offsets.back()));
		start = end;
		}
	CloseStdioFile(f);
	}

void Super5::RunAndWrite(MultiSequence &InputSeqs, TREEPERM Perm, const string &OutputPattern,
  size_t BatchBytes)
	{
	RunCentroids(InputSeqs, Perm);
	vector<uint> Order;
	const bool InputOrder = opt(input_order);
	if (!InputOrder) opt(tree_order);
	GetOutputGSIs(InputOrder, Order);
	const uint Seed = optset_perturb ? opt(perturb) : 0;
	auto write = [&](MultiSequence &MSA, TREEPERM p)
		{
		m_CentroidMSA = &MSA;
		string FileName = OutputPattern;
		if (OutputPattern.find('@') != string::npos)
			MakeReplicateFileName(OutputPattern, p, Seed, FileName);
		WriteExtendedMFA(FileName, Order, BatchBytes);
		MSA.Clear();
		};
	if (Perm == TP_All)
		{
		write(m_S4.m_FinalMSA_None, TP_None);
		write(m_S4.m_FinalMSA_ABC, TP_ABC);
		write(m_S4.m_FinalMSA_ACB, TP_ACB);
		write(m_S4.m_FinalMSA_BCA, TP_BCA);
		}
	else
		write(m_S4.m_FinalMSA, Perm);
	m_CentroidMSA = nullptr;
	vector<string>().swap(m_GSIToMemberCentroidPath);
	}

void cmd_super5()
	{
	if (optset_mega)
		Die("-super5 does not support -mega, use -super7");

	MultiSequence InputSeqs;
	LoadInput(InputSeqs);

	string &OutputPattern = opt(output);
	if (OutputPattern.empty())
		Die("Must set -output");

	bool Nucleo = false;
	if (opt(nt))
		Nucleo = true;
	else if (opt(amino))
		Nucleo = false;
	else
		Nucleo = InputSeqs.GuessIsNucleo();

	SetAlpha(Nucleo ? ALPHA_Nucleo : ALPHA_Amino);
	InitProbcons();

	if (optset_diversified)
		Die("-diversified not supported");
	if (optset_replicates)
		Die("-replicates not supported");
	if (optset_stratified)
		Die("-stratified not supported");

	TREEPERM Perm = TP_None;
	if (optset_perm)
		Perm = StrToTREEPERM(opt(perm));

	if (Perm == TP_All && OutputPattern.find('@') == string::npos)
		Die("Must be '@' in output filename with -perm all");

	Super5 S5;
	S5.SetOpts();
	S5.RunAndWrite(InputSeqs, Perm, OutputPattern);
#if SEQ_TRACE
	Sequence::AllocReport("final");
#endif
	}
