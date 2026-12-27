#pragma once

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#define SPLASH_LOOPRES_MAX_SOURCES 32u

struct LoopResStoreParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t slot;
  uint32_t bankStrideRows;
};

struct LoopResNormParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t srcSlot;
  uint32_t bankStrideRows;
};

struct LoopResQueryParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t queryRank;
  uint32_t siteIdx;
  uint32_t passSlot;
  uint32_t numSites;
  uint32_t pad0;
  uint32_t pad1;
};

struct LoopResRouteParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t numHeads;
  uint32_t headDim;
  uint32_t numSources;
  uint32_t siteIdx;
  uint32_t numRelSlots;
  uint32_t bankStrideRows;
  uint32_t srcSlots[SPLASH_LOOPRES_MAX_SOURCES];
  uint32_t keyIds[SPLASH_LOOPRES_MAX_SOURCES];
  uint32_t relIds[SPLASH_LOOPRES_MAX_SOURCES];
};
