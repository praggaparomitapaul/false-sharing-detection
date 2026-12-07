//===- FSDetect.cpp - compile-time false-sharing warning pass ------------------===//
//
// Part B of the project: a small LLVM analysis pass that only READS the code and
// predicts where false sharing can happen. It never changes the program.
//
// HEURISTIC (instructor asked: "what heuristic will your pass use?")
// ----------------------------------------------------------------------------
// Rule 1  "tid-indexed-store" (OpenMP and general code)
//   A store is flagged when ALL of these hold:
//     (a) the address is computed as  base + idx * stride  (a GEP chain) where idx
//         depends on a THREAD ID.  Thread-ID sources: the result of
//         omp_get_thread_num(); integer fields read from a pthread start routine's
//         argument (e.g. args->id); and function parameters that receive a thread ID
//         at some call site (simple inter-procedural propagation).  Data-flow is
//         followed through casts, arithmetic, phi/select and local variables
//         (stack slots), so it works at -O0 as well as at -O2/-O3.
//     (b) the base is SHARED memory, i.e. not a local (stack) array of the thread.
//     (c) the distance in bytes between two neighbouring threads' elements
//         ("stride" = element size x multiplier of the thread ID) is NOT a multiple of
//         the cache-line size L.  Example: long cnt[T]; cnt[tid]++  -> stride 8 < 64.
//         A slot padded to L bytes (stride 64) is not flagged.
// Rule 2  "pthread-arg-struct-store"
//   pthread_create(&t, attr, worker, &args[i]) passes each thread a pointer into an
//   array. If worker() stores into *its argument struct and sizeof(args[0]) is not a
//   multiple of L, neighbouring threads' structs share a line -> flagged.
//   (This is the classic Phoenix linear_regression-pthread pattern.)
//
//   If the thread-ID-dependent index also changes inside the loop (e.g. out[i] with
//   i running from args->start), the warning is downgraded to "tid-chunk-store":
//   only the edges of neighbouring chunks can share a line.
//
// Each warning reports the loop depth of the store and "hot" = the store is inside
// the deepest loop of its function. CONSERVATIVE mode (as the instructor suggested,
// "err on the side of caution") counts every warning; STRICT mode counts only
// "high" warnings = hot AND rule is tid-indexed-store or pthread-arg-struct-store.
//
// Known limits (to discuss in the report): it does not know the base address
// alignment, the run-time thread count, how often the store executes, or whether the
// threads really run at the same time; it can therefore flag stores where no false
// sharing happens at run time (false positives), and it misses sharing created
// through pointers it cannot follow (false negatives).
//
// Usage:
//   opt -load-pass-plugin=./FSDetect.so -passes=fs-detect -disable-output in.ll
//   options: -fs-line-size=<bytes> (default 64)
// Output on stderr, one CSV line per warning:
//   FSWARN,<module>,<file>,<line>,<function>,<rule>,<stride>,<L>,<loop_depth>,<hot>,<high>
//   FSSUMMARY,<module>,<n_warnings>,<n_high>
//===----------------------------------------------------------------------------===//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tuple>

using namespace llvm;

static cl::opt<unsigned> LineSize("fs-line-size", cl::init(64),
                                  cl::desc("cache line size in bytes"));

namespace {

using VSet = DenseSet<const Value *>;

struct Warning {
  std::string File, Func, Rule;
  unsigned Line;
  long long Stride;
  unsigned Depth;
  bool Hot;
  bool High; // hot AND a strong rule -> counted in STRICT mode
};

// ---------------------------------------------------------------- helpers
static bool isTidCall(const Value *V) {
  if (const auto *CB = dyn_cast<CallBase>(V))
    if (const Function *F = CB->getCalledFunction()) {
      StringRef N = F->getName();
      return N == "omp_get_thread_num" || N == "omp_get_thread_num_";
    }
  return false;
}

static Value *stripIntCasts(Value *V) {
  while (isa<SExtInst>(V) || isa<ZExtInst>(V) || isa<TruncInst>(V))
    V = cast<Instruction>(V)->getOperand(0);
  return V;
}

// At -O0 a pointer is often kept in a stack slot: p = load(slot) where the slot was
// written exactly once.  Follow such loads back to the stored value.
static Value *resolveLocal(Value *V) {
  for (int Step = 0; Step < 8; ++Step) {
    V = V->stripPointerCasts();
    auto *LI = dyn_cast<LoadInst>(V);
    if (!LI)
      return V;
    auto *AI = dyn_cast<AllocaInst>(LI->getPointerOperand()->stripPointerCasts());
    if (!AI)
      return V;
    Value *Stored = nullptr;
    for (User *U : AI->users()) {
      if (auto *SI = dyn_cast<StoreInst>(U)) {
        if (SI->getPointerOperand()->stripPointerCasts() != AI)
          return V; // the slot's address itself escapes
        if (Stored && Stored != SI->getValueOperand())
          return V; // written more than once
        Stored = SI->getValueOperand();
      } else if (isa<LoadInst>(U)) {
        continue;
      } else if (auto *II = dyn_cast<IntrinsicInst>(U)) {
        if (II->isLifetimeStartOrEnd() || isa<DbgInfoIntrinsic>(II))
          continue;
        return V;
      } else {
        return V;
      }
    }
    if (!Stored)
      return V;
    V = Stored;
  }
  return V;
}

struct IdxInfo {
  Value *Idx;
  uint64_t ElemSize;
};

// Walk a chain of GEPs (through casts and -O0 stack slots) and collect every
// variable index with the size of the element it steps over. Returns the base pointer.
static Value *collectChain(Value *Ptr, const DataLayout &DL,
                           SmallVectorImpl<IdxInfo> &Out) {
  Value *V = Ptr;
  for (int Depth = 0; Depth < 16; ++Depth) {
    V = resolveLocal(V);
    auto *GEP = dyn_cast<GEPOperator>(V);
    if (!GEP)
      return V;
    for (auto GTI = gep_type_begin(GEP), E = gep_type_end(GEP); GTI != E; ++GTI) {
      if (GTI.isStruct())
        continue;
      Value *Idx = GTI.getOperand();
      if (isa<Constant>(Idx))
        continue;
      uint64_t Sz = DL.getTypeAllocSize(GTI.getIndexedType()).getKnownMinValue();
      Out.push_back({Idx, Sz});
    }
    V = GEP->getPointerOperand();
  }
  return V;
}

static uint64_t minNZ(uint64_t A, uint64_t B) {
  if (!A) return B;
  if (!B) return A;
  return std::min(A, B);
}

// How much does V change when the thread ID changes by 1?  (1 = conservative.)
static uint64_t scaleOf(Value *V, const VSet &T, SmallPtrSetImpl<Value *> &Seen,
                        int Depth = 0) {
  V = stripIntCasts(V);
  if (!T.count(V))
    return 0;
  if (Depth > 12 || !Seen.insert(V).second)
    return 1;
  uint64_t R = 0;
  if (auto *BO = dyn_cast<BinaryOperator>(V)) {
    Value *A = BO->getOperand(0), *B = BO->getOperand(1);
    switch (BO->getOpcode()) {
    case Instruction::Mul:
      if (auto *C = dyn_cast<ConstantInt>(B))
        R = scaleOf(A, T, Seen, Depth + 1) * C->getZExtValue();
      else if (auto *C = dyn_cast<ConstantInt>(A))
        R = scaleOf(B, T, Seen, Depth + 1) * C->getZExtValue();
      else
        R = 1;
      break;
    case Instruction::Shl:
      if (auto *C = dyn_cast<ConstantInt>(B)) {
        uint64_t S = scaleOf(A, T, Seen, Depth + 1);
        R = (C->getZExtValue() < 32) ? (S << C->getZExtValue()) : 1;
      } else
        R = 1;
      break;
    case Instruction::Add:
    case Instruction::Sub:
    case Instruction::Or:
    case Instruction::Xor:
      R = minNZ(scaleOf(A, T, Seen, Depth + 1), scaleOf(B, T, Seen, Depth + 1));
      break;
    default:
      R = 1;
    }
  } else if (auto *PN = dyn_cast<PHINode>(V)) {
    for (Value *In : PN->incoming_values())
      R = minNZ(R, scaleOf(In, T, Seen, Depth + 1));
  } else if (auto *SI = dyn_cast<SelectInst>(V)) {
    R = minNZ(scaleOf(SI->getTrueValue(), T, Seen, Depth + 1),
              scaleOf(SI->getFalseValue(), T, Seen, Depth + 1));
  }
  return R ? R : 1;
}

// Does the thread-ID-dependent value V change from one iteration of loop Lp to the
// next?  (e.g. i = args->start ... i++  -> yes;   tid = omp_get_thread_num() -> no)
// Only the thread-ID-dependent operands are followed.
static bool variesInLoop(Value *V, const Loop *Lp, const VSet &T,
                         SmallPtrSetImpl<Value *> &Seen, int Depth = 0) {
  auto *I = dyn_cast<Instruction>(V);
  if (!Lp || !I || Depth > 16 || !Seen.insert(I).second)
    return false;
  if (isa<PHINode>(I) && Lp->contains(I->getParent()))
    return true;
  if (auto *LD = dyn_cast<LoadInst>(I)) {
    if (auto *AI = dyn_cast<AllocaInst>(LD->getPointerOperand()->stripPointerCasts()))
      for (User *U : AI->users())
        if (auto *SI = dyn_cast<StoreInst>(U))
          if (SI->getPointerOperand()->stripPointerCasts() == AI &&
              Lp->contains(SI->getParent()))
            return true;
    return false;
  }
  if (isa<CallBase>(I))
    return false;
  for (Value *Op : I->operands())
    if (T.count(Op) && variesInLoop(Op, Lp, T, Seen, Depth + 1))
      return true;
  return false;
}

static Value *chainBase(Value *P) {
  P = P->stripPointerCasts();
  while (auto *G = dyn_cast<GEPOperator>(P))
    P = G->getPointerOperand()->stripPointerCasts();
  return P;
}

// Stride (bytes) between consecutive elements addressed by a pthread_create argument
// such as &args[i].  0 = unknown / not an array element.
static uint64_t argArrayStride(Value *Arg, const DataLayout &DL) {
  SmallVector<IdxInfo, 4> Idx;
  collectChain(Arg, DL, Idx);
  uint64_t Best = 0;
  for (auto &I : Idx)
    Best = minNZ(Best, I.ElemSize);
  return Best;
}

// ---------------------------------------------------------------- the pass
struct FSDetectPass : PassInfoMixin<FSDetectPass> {
  static bool isRequired() { return true; } // also run on -O0 (optnone) functions

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    const DataLayout &DL = M.getDataLayout();
    auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    const uint64_t L = LineSize;

    // pthread start routines and the strides of the arguments passed to them.
    // &args[i] in a loop gives a variable-index GEP (stride = element size); if the
    // compiler unrolled the loop we see &args[0], &args[1], ... with constant
    // offsets, and the stride is the smallest distance between two of them.
    std::map<const Function *, SmallVector<uint64_t, 2>> Starts;
    std::map<const Function *, std::map<const Value *, std::set<int64_t>>> StartOffs;
    for (Function &F : M)
      for (Instruction &I : instructions(F))
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (Function *Callee = CB->getCalledFunction())
            if (Callee->getName() == "pthread_create" && CB->arg_size() >= 4)
              if (auto *Start =
                      dyn_cast<Function>(CB->getArgOperand(2)->stripPointerCasts())) {
                Value *Arg = CB->getArgOperand(3);
                Starts[Start].push_back(argArrayStride(Arg, DL));
                if (Arg->getType()->isPointerTy()) {
                  APInt Off(DL.getIndexTypeSizeInBits(Arg->getType()), 0);
                  const Value *B = Arg->stripAndAccumulateInBoundsConstantOffsets(DL, Off);
                  StartOffs[Start][B].insert(Off.getSExtValue());
                }
              }
    for (auto &KV : StartOffs)
      for (auto &BO : KV.second) {
        uint64_t MinDiff = 0;
        int64_t Prev = 0;
        bool First = true;
        for (int64_t O : BO.second) {
          if (!First)
            MinDiff = minNZ(MinDiff, (uint64_t)(O - Prev));
          Prev = O;
          First = false;
        }
        if (MinDiff)
          Starts[KV.first].push_back(MinDiff);
      }

    // thread-ID taint, with simple inter-procedural propagation through parameters
    std::map<const Function *, std::set<unsigned>> TaintedArgs;
    std::map<const Function *, VSet> Taint, ArgDerivedMap;
    for (int Round = 0; Round < 6; ++Round) {
      bool NewArgs = false;
      for (Function &F : M) {
        if (F.isDeclaration())
          continue;
        VSet &T = Taint[&F];
        VSet &AD = ArgDerivedMap[&F];
        computeTaint(F, TaintedArgs[&F], Starts.count(&F) > 0, T, AD);
        for (Instruction &I : instructions(F))
          if (auto *CB = dyn_cast<CallBase>(&I))
            if (Function *Callee = CB->getCalledFunction())
              if (!Callee->isDeclaration())
                for (unsigned A = 0; A < CB->arg_size() && A < Callee->arg_size(); ++A)
                  if (T.count(stripIntCasts(CB->getArgOperand(A))) ||
                      T.count(CB->getArgOperand(A)))
                    NewArgs |= TaintedArgs[Callee].insert(A).second;
      }
      if (!NewArgs)
        break;
    }

    // look at every store
    std::vector<Warning> Warns;
    std::set<std::tuple<std::string, unsigned, std::string, std::string>> Dedup;
    for (Function &F : M) {
      if (F.isDeclaration())
        continue;
      LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
      unsigned MaxDepth = 0;
      for (BasicBlock &BB : F)
        MaxDepth = std::max(MaxDepth, LI.getLoopDepth(&BB));
      const VSet &T = Taint[&F];
      const VSet &AD = ArgDerivedMap[&F];
      bool IsStart = Starts.count(&F) > 0;

      for (Instruction &I : instructions(F)) {
        auto *SI = dyn_cast<StoreInst>(&I);
        if (!SI)
          continue;
        SmallVector<IdxInfo, 4> Idx;
        Value *Base = collectChain(SI->getPointerOperand(), DL, Idx);
        const Value *Obj = getUnderlyingObject(Base);
        if (isa<AllocaInst>(Obj))
          continue; // thread-private stack memory

        std::string Rule;
        long long Stride = -1;
        const Loop *Lp = LI.getLoopFor(SI->getParent());
        // Rule 1
        uint64_t Best = 0;
        bool Varies = false;
        for (auto &II : Idx) {
          Value *X = stripIntCasts(II.Idx);
          if (!T.count(X) && !T.count(II.Idx))
            continue;
          SmallPtrSet<Value *, 16> Seen, Seen2;
          uint64_t S = II.ElemSize * scaleOf(II.Idx, T, Seen);
          if (S % L != 0) {
            Best = minNZ(Best, S);
            Varies |= variesInLoop(II.Idx, Lp, T, Seen2);
          }
        }
        if (Best) {
          // same slot updated every iteration -> classic false sharing;
          // index walks through memory (chunk boundaries) -> weaker evidence
          Rule = Varies ? "tid-chunk-store" : "tid-indexed-store";
          Stride = (long long)Best;
        }
        // Rule 2
        if (Rule.empty() && IsStart &&
            (AD.count(Base->stripPointerCasts()) || AD.count(Obj))) {
          uint64_t S = 0;
          for (uint64_t X : Starts[&F])
            S = minNZ(S, X);
          if (S && S % L != 0) {
            Rule = "pthread-arg-struct-store";
            Stride = (long long)S;
          } else if (!S) {
            Rule = "pthread-arg-unknown-stride";
          }
        }
        if (Rule.empty())
          continue;

        unsigned Line = 0;
        std::string File = M.getSourceFileName();
        if (const DILocation *Loc = SI->getDebugLoc().get()) {
          Line = Loc->getLine();
          if (!Loc->getFilename().empty())
            File = Loc->getFilename().str();
        }
        auto Key = std::make_tuple(File, Line, F.getName().str(), Rule);
        if (!Dedup.insert(Key).second)
          continue;
        unsigned D = LI.getLoopDepth(SI->getParent());
        bool IsHot = D > 0 && D == MaxDepth;
        bool Strong = Rule == "tid-indexed-store" || Rule == "pthread-arg-struct-store";
        Warns.push_back({File, F.getName().str(), Rule, Line, Stride, D, IsHot,
                         IsHot && Strong});
      }
    }

    unsigned High = 0;
    for (auto &W : Warns) {
      High += W.High;
      errs() << "FSWARN," << M.getSourceFileName() << "," << W.File << "," << W.Line
             << "," << W.Func << "," << W.Rule << "," << W.Stride << "," << L << ","
             << W.Depth << "," << (W.Hot ? 1 : 0) << "," << (W.High ? 1 : 0) << "\n";
    }
    errs() << "FSSUMMARY," << M.getSourceFileName() << "," << Warns.size() << ","
           << High << "\n";
    return PreservedAnalyses::all();
  }

  // T  = values that depend on a thread ID
  // AD = pointers derived from a pthread start routine's argument
  static void computeTaint(Function &F, const std::set<unsigned> &TArgs, bool IsStart,
                           VSet &T, VSet &AD) {
    VSet TMem, ADMem; // stack slots holding a tainted value / an arg-derived pointer
    for (unsigned A : TArgs)
      if (A < F.arg_size())
        T.insert(F.getArg(A));
    if (IsStart && F.arg_size() > 0)
      AD.insert(F.getArg(0));

    bool Changed = true;
    for (int Iter = 0; Changed && Iter < 50; ++Iter) {
      Changed = false;
      for (Instruction &I : instructions(F)) {
        if (auto *SI = dyn_cast<StoreInst>(&I)) {
          if (auto *AI = dyn_cast<AllocaInst>(SI->getPointerOperand()->stripPointerCasts())) {
            Value *Val = SI->getValueOperand();
            if (T.count(Val) && TMem.insert(AI).second)
              Changed = true;
            if (AD.count(Val->stripPointerCasts()) && ADMem.insert(AI).second)
              Changed = true;
          }
          continue;
        }
        bool IsT = false, IsAD = false;
        if (isTidCall(&I)) {
          IsT = true;
        } else if (auto *LD = dyn_cast<LoadInst>(&I)) {
          Value *P = LD->getPointerOperand()->stripPointerCasts();
          if (auto *AI = dyn_cast<AllocaInst>(P)) {
            IsT = TMem.count(AI);
            IsAD = ADMem.count(AI);
          }
          // in a pthread start routine, integers read from the argument struct
          // (args->id, args->tid ...) are treated as thread IDs
          if (IsStart && LD->getType()->isIntegerTy() && AD.count(chainBase(P)))
            IsT = true;
        } else if (isa<GetElementPtrInst>(&I) ||
                   (isa<CastInst>(&I) && I.getType()->isPointerTy())) {
          for (Value *Op : I.operands())
            if (AD.count(Op)) { IsAD = true; break; }
        } else if (isa<BinaryOperator>(&I) || isa<CastInst>(&I) || isa<PHINode>(&I) ||
                   isa<SelectInst>(&I)) {
          for (Value *Op : I.operands())
            if (T.count(Op)) { IsT = true; break; }
        }
        if (IsT && T.insert(&I).second)
          Changed = true;
        if (IsAD && AD.insert(&I).second)
          Changed = true;
      }
    }
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "FSDetect", "1.0", [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == "fs-detect") {
                    MPM.addPass(FSDetectPass());
                    return true;
                  }
                  return false;
                });
          }};
}
