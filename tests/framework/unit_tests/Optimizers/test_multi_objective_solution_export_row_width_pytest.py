# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
  Regression test for a solution-export row-width defect in
  MultiObjectiveGeneticAlgorithm._resolveNewGeneration: for each survivor, any solutionExport
  output var not already set on the row was only filled in `if var in cachedOutputs`, with no
  else branch -- a cache miss (e.g. a survivor whose cached entry came from a legacy/backfilled
  checkpoint, or any other reason _retrieveCachedOutputs comes back empty for that var) silently
  dropped the column from that one row instead of padding it, so that row ended up narrower than
  every other row. solutionExport is a fixed-width array (cached_ndarray), so the next row written
  with the full column set then raised "OSError: Tried to add new data to cNDarray. Need N
  entries in array, but got M" -- reproduced live on a production job restarting from a
  checkpoint whose cache did not cover every survivor. The fix pads any unresolved var with NaN
  so every row carries the same fixed column set.
"""
import numpy as np
import xarray as xr

from ravenframework.Optimizers.MultiObjectiveGeneticAlgorithm import MultiObjectiveGeneticAlgorithm


class _FakeSolutionExport:
  """Minimal stand-in exposing just the getVars('input'/'output') interface _resolveNewGeneration calls."""
  def getVars(self, kind=None):
    """
      @ In, kind, str, optional, 'input' or 'output'
      @ Out, names, list, variable names of that kind
    """
    if kind == 'input':
      return ['x1', 'x2']
    if kind == 'output':
      return ['obj1', 'obj2', 'maxPinBU', 'LHGR_Fq']
    return ['x1', 'x2', 'obj1', 'obj2', 'maxPinBU', 'LHGR_Fq']


def _makeMoga():
  """
    Bare MultiObjectiveGeneticAlgorithm instance with just enough state set to exercise
    _resolveNewGeneration's per-survivor solution-export loop directly.
    @ In, None
    @ Out, (moga, exported), tuple of (MultiObjectiveGeneticAlgorithm, list) minimal instance and
      a list collecting every row handed to _updateSolutionExport
  """
  moga = MultiObjectiveGeneticAlgorithm()
  moga.toBeSampled = {'x1': 'dist', 'x2': 'dist'}
  moga._objectiveVar = ['obj1', 'obj2']
  moga._minMax = ['min', 'max']
  moga._writeSteps = 'every'
  moga.batchId = 3
  moga.counter = 2
  moga.dependentSample = {}
  moga._constraintFunctions = []
  moga._impConstraintFunctions = []
  moga._solutionExport = _FakeSolutionExport()
  moga._populationCache = {}
  moga._updateConvergence = lambda traj, new, old, acceptable: False
  moga._closeTrajectory = lambda *args, **kwargs: None
  moga._optPointHistory = {0: []}
  moga._stepTracker = {0: {}}
  # minimal stand-ins for the trailing "update Pareto best point" block, which
  # _resolveNewGeneration always runs regardless of the per-survivor export loop above it
  moga.multiBestPoint = {}
  moga.multiBestOutputs = {}
  moga.multiBestMinObjVals = []
  moga.multiBestRank = np.array([])
  moga.multiBestCD = np.array([])
  moga.multiBestConstraintVals = []
  moga.multiBestFitVals = xr.Dataset()
  exported = []
  moga._updateSolutionExport = lambda traj, rlzDict, acceptable, rejectReason: exported.append(dict(rlzDict))
  return moga, exported


def test_cache_miss_pads_missing_output_instead_of_narrowing_the_row():
  """
    Two survivors: one whose chromosome has a cached entry covering every requested output
    (maxPinBU, LHGR_Fq), and one whose cached entry is missing LHGR_Fq entirely (as a
    backfilled-from-legacy-checkpoint entry might be, or any other partial cache hit). Both
    exported rows must carry the exact same set of keys -- the second row's LHGR_Fq must be
    padded (NaN), not omitted, so a fixed-width solutionExport array never sees a width mismatch.
  """
  moga, exported = _makeMoga()
  moga.population = xr.DataArray(
      np.array([[1.0, 2.0], [3.0, 4.0]], dtype=float),
      dims=['chromosome', 'Gene'],
      coords={'chromosome': [0, 1], 'Gene': ['x1', 'x2']},
  )
  moga.popMinObjVals = [[-10.0, -20.0], [-30.0, -40.0]]
  moga.popRanks = xr.DataArray([1, 1], dims=['chromosome'])
  moga.popCrowdingDist = xr.DataArray([0.1, 0.2], dims=['chromosome'])
  moga.popAges = None
  moga.popFitVals = {'obj1': xr.DataArray([0.5, 0.6], dims=['chromosome']),
                      'obj2': xr.DataArray([0.7, 0.8], dims=['chromosome'])}
  # Chromosome (1.0, 2.0) has a full cached entry; chromosome (3.0, 4.0)'s cached entry is
  # missing LHGR_Fq -- simulating a partial cache hit.
  moga._populationCache = {
      (1.0, 2.0): [{'maxPinBU': 45.3, 'LHGR_Fq': 1.1}],
      (3.0, 4.0): [{'maxPinBU': 60.0}],
  }
  # _resolveNewGeneration sizes its per-survivor export loop off rlz's own sample count, so rlz
  # needs one row per survivor even though neither survivor's outputs come from it -- both are
  # resolved purely from the cache, confirmed by rlz carrying neither maxPinBU nor LHGR_Fq.
  rlz = xr.Dataset({
      'x1': xr.DataArray([0.0, 0.0], dims=['RAVEN_sample_ID']),
      'x2': xr.DataArray([0.0, 0.0], dims=['RAVEN_sample_ID']),
  })

  moga._resolveNewGeneration(0, rlz, {'step': 1}, None, None, None, None)

  assert len(exported) == 2
  keysByRow = [set(row.keys()) for row in exported]
  assert keysByRow[0] == keysByRow[1], (
      f'exported rows have mismatched column sets: {keysByRow[0]} vs {keysByRow[1]}')
  byX1 = {row['x1']: row for row in exported}
  assert byX1[1.0]['LHGR_Fq'] == 1.1
  assert np.isnan(byX1[3.0]['LHGR_Fq'])


if __name__ == '__main__':
  from pytest_runner import run_module
  run_module(__file__)
