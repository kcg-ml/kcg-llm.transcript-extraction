package stage

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t3-transcriptextraction-job/store"

	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t3-transcriptextraction-job/run"
	"github.com/kcg-ml/kcg-llm.transcript-extraction/internal/t4-transcriptextraction-chain/chainunit"
)

// TextExportFolderName is the folder of the export that holds text only.
const TextExportFolderName = "extract.telegram-log.vlad"

// ImageExportFolderName is the folder of the export that holds the photos.
const ImageExportFolderName = "extract.telegram-log.vlad-images"

// StageNameList names the stages a reader can run on their own.
var StageNameList = []string{"extract", "split", "references", "windows",
	"relevance-windows", "relevance-solo", "relevance-consensus", "photos",
	"photo-index", "aggregate", "rules", "all"}

// ChainSettings holds the options of one chain run.
type ChainSettings struct {
	ProjectFolderPath  string
	StageName          string
	JobSettings        store.JobSettings
	VisionModelName    string
	VisionProviderName string
	RunModelStages     bool
}

// RunRuleStage runs one rule stage and reports how long it took.
func RunRuleStage(stageName string, stageFunction func() error) error {
	fmt.Printf("\n$ %s\n", stageName)
	startedAt := time.Now()
	runError := stageFunction()
	fmt.Printf("  %.1fs\n", time.Since(startedAt).Seconds())
	if runError != nil {
		fmt.Printf("  FAILED: %v\n", runError)
	}
	return runError
}

// JobPassCap is the most passes one job may take before the run reports that
// it did not converge. A split tree grows 1 level per pass, and the deepest
// tree of this app takes 3 levels.
const JobPassCap = 8

// RunJobStage runs one durable job to convergence.
//
// A job whose prompt set grows while it runs needs several passes: pass 1
// answers the 10-message windows, the rollup then builds the 100-message
// prompts from those answers, and the next pass answers them. Each pass reads
// the answers on disk, so a killed run resumes at the pass it stopped in and
// makes no call for a unit that already has an answer.
func RunJobStage(settings ChainSettings, jobName string, nextPassFunction func() error) error {
	unitList, unitError := chainunit.LoadUnitList(settings.ProjectFolderPath, jobName)
	if unitError != nil {
		return unitError
	}
	jobSettings := settings.JobSettings
	jobSettings.JobName = jobName
	if jobName == chainunit.JobNamePhotoContent {
		if settings.VisionModelName == "" {
			fmt.Println("\nskipped the photo model calls: give --vision-model to run them")
			return nil
		}
		jobSettings.ModelName = settings.VisionModelName
		jobSettings.ProviderName = settings.VisionProviderName
	}
	_ = unitList
	previousPendingCount := -1
	for passIndex := 1; passIndex <= JobPassCap; passIndex++ {
		if nextPassFunction != nil {
			if passError := nextPassFunction(); passError != nil {
				return passError
			}
		}
		passUnitList, passError := chainunit.LoadUnitList(settings.ProjectFolderPath, jobName)
		if passError != nil {
			return passError
		}
		pendingUnitList := pendingUnitListOf(settings.ProjectFolderPath, jobName, passUnitList)
		fmt.Printf("\n$ job --job %s  pass %d: %d units, %d pending\n", jobName,
			passIndex, len(passUnitList), len(pendingUnitList))
		if len(pendingUnitList) == 0 {
			fmt.Printf("job %s converged after %d passes: %d units answered\n",
				jobName, passIndex, len(passUnitList))
			return nil
		}
		if len(pendingUnitList) >= previousPendingCount && previousPendingCount >= 0 {
			return fmt.Errorf("job %s made no progress in pass %d: %d units still pending",
				jobName, passIndex, len(pendingUnitList))
		}
		previousPendingCount = len(pendingUnitList)
		exitCode := run.Run(settings.ProjectFolderPath, jobSettings, pendingUnitList)
		if exitCode != 0 && exitCode != 2 {
			return fmt.Errorf("job %s exited with code %d", jobName, exitCode)
		}
	}
	return fmt.Errorf("job %s did not converge in %d passes", jobName, JobPassCap)
}

// pendingUnitListOf returns the units of one job that hold no answer yet.
//
// The done file is the answer record, so a unit with a done file is never
// called again, even when a later pass lists it.
func pendingUnitListOf(projectFolderPath string, jobName string,
	unitList []store.JobUnit) []store.JobUnit {
	pendingUnitList := make([]store.JobUnit, 0, len(unitList))
	for _, jobUnit := range unitList {
		doneFilePath := filepath.Join(projectFolderPath, "model-answer", "job", jobName,
			"done", jobUnit.UnitId+".txt")
		if _, statError := os.Stat(doneFilePath); statError == nil {
			continue
		}
		pendingUnitList = append(pendingUnitList, jobUnit)
	}
	return pendingUnitList
}
