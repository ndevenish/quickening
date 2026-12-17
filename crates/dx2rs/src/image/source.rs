//! Select an image source once per imageset. Keep sequential NeXus block
//! decoding statically dispatched inside the spotfinding loops.
use super::{files::FileSequence, *};
use crate::{ExperimentList, format::nxmx::Nxmx};
use std::path::Path;

#[derive(Debug)]
pub enum Source {
    Nexus(Box<NexusImageSource>),
    Files(FileSequence),
}

impl Source {
    pub fn open(list: &ExperimentList, index: usize) -> Result<(Self, Option<Vec<bool>>)> {
        let set = list
            .imagesets
            .get(index)
            .ok_or_else(|| ImageError("missing imageset".into()))?;
        let path = Path::new(&set.template);
        if set.single_file_indices.is_none()
            && path
                .file_name()
                .is_some_and(|s| s.to_string_lossy().contains('#'))
        {
            let mut range = [i64::MAX, i64::MIN];
            for scan in list
                .experiments
                .iter()
                .filter(|e| e.imageset == Some(index))
                .filter_map(|e| list.scan(e))
            {
                range[0] = range[0].min(scan.image_range[0]);
                range[1] = range[1].max(scan.image_range[1]);
            }
            return Ok((Self::Files(FileSequence::open(path, range)?), None));
        }
        let nx = Nxmx::open(path)?;
        let source = NexusImageSource::from_nxmx(&nx)?;
        let mask = nx
            .static_mask()?
            .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)));
        Ok((Self::Nexus(Box::new(source)), mask))
    }
    pub fn boxed(self) -> Box<dyn ImageSource> {
        match self {
            Self::Nexus(n) => n,
            Self::Files(f) => Box::new(f),
        }
    }
}

pub trait SequentialSource: ImageSource {
    fn pixels<'a>(
        &self,
        raw: &'a RawChunk,
        scratch: &'a mut ImageBuf,
    ) -> Result<impl FnMut() -> Result<u32> + 'a>;
}
impl SequentialSource for NexusImageSource {
    fn pixels<'a>(
        &self,
        raw: &'a RawChunk,
        _: &'a mut ImageBuf,
    ) -> Result<impl FnMut() -> Result<u32> + 'a> {
        let mut chunk = self.chunk_pixels(raw)?;
        Ok(move || chunk.read())
    }
}
impl SequentialSource for FileSequence {
    fn pixels<'a>(
        &self,
        raw: &'a RawChunk,
        scratch: &'a mut ImageBuf,
    ) -> Result<impl FnMut() -> Result<u32> + 'a> {
        self.decode_into(raw, scratch)?;
        let mut i = 0;
        Ok(move || {
            if i == scratch.len() {
                return Err(ImageError("read beyond image".into()));
            }
            let x = scratch.get(i);
            i += 1;
            Ok(x)
        })
    }
}
