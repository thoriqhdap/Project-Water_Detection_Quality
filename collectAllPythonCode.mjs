// collectAllPythonCode.mjs

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ==================== KONFIGURASI ====================
const CONFIG = {
  projectRoot: __dirname,
  outputFile: 'ALL_PYTHON_CODE.txt',
  
  // ===== FOLDER YANG DIABAIKAN =====
  excludeDirs: [
    'venv',
    '__pycache__',
    '.git',
    'node_modules',
    '.pytest_cache',
    '.idea',
    '.vscode',
    
    // Dataset folders (terlalu besar, banyak gambar)
    'data/raw',
    'data\\raw',
    
    // Checkpoints (file .pth besar)
    'checkpoints',
    
    // Logs (banyak file log)
    'logs/tensorboard',
    'logs\\tensorboard',
    
    // Outputs (gambar hasil prediksi)
    'outputs/predictions/images',
    'outputs\\predictions\\images',
    'outputs/visualizations',
    'outputs\\visualizations',
  ],
  
  // ===== FILE EXTENSION YANG DIAMBIL =====
  includeExtensions: [
    '.py',      // Python files
    '.yaml',    // Config files
    '.yml',     // Config files
    '.txt',     // Requirements, etc
    '.md',      // Documentation
    '.sh',      // Shell scripts
    '.bat',     // Batch scripts
    '.ps1',     // PowerShell scripts
    '.json',    // JSON configs (kecuali yang besar)
    '.csv',     // CSV data (kecuali yang besar)
  ],
  
  // ===== FILE EXTENSION YANG DIABAIKAN =====
  excludeExtensions: [
    // Images
    '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.svg', '.ico', '.webp', '.tiff', '.psd', '.ai',
    
    // Videos
    '.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm',
    
    // Audio
    '.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a',
    
    // Archives
    '.zip', '.rar', '.7z', '.tar', '.gz', '.bz2',
    
    // Binary/Model files
    '.pth', '.pt', '.onnx', '.h5', '.pkl', '.pickle', '.npy', '.npz',
    
    // Documents
    '.pdf', '.docx', '.xlsx', '.pptx',
    
    // Executables
    '.exe', '.dll', '.so', '.dylib', '.bin',
    
    // Cache
    '.pyc', '.pyo', '.pyd',
  ],
  
  // ===== FILE SPESIFIK YANG DIABAIKAN =====
  excludeFiles: [
    'training_history.json',  // File history training (besar)
    'preprocessing_stats.json', // Stats processing
    'dataset_stats.json',
    'results.json',
  ],
  
  // ===== MAX FILE SIZE (dalam KB) =====
  maxFileSizeKB: 500, // Skip file > 500KB (biasanya dataset/binary)
};

// ==================== HELPER FUNCTIONS ====================

/**
 * Cek apakah folder harus diabaikan
 */
function shouldExcludeDir(dirPath) {
  const dirName = path.basename(dirPath);
  
  // Skip hidden folders
  if (dirName.startsWith('.')) return true;
  
  // Skip folders in exclude list
  return CONFIG.excludeDirs.some(excluded => {
    // Normalize path separators
    const normalizedPath = dirPath.replace(/\\/g, '/');
    const normalizedExcluded = excluded.replace(/\\/g, '/');
    
    return normalizedPath.includes(normalizedExcluded) || dirName === excluded;
  });
}

/**
 * Cek apakah file valid untuk diambil
 */
function isValidFile(filename, filePath) {
  const ext = path.extname(filename).toLowerCase();
  const basename = path.basename(filename);
  
  // 1. Cek ekstensi yang diabaikan
  if (CONFIG.excludeExtensions.includes(ext)) {
    return false;
  }
  
  // 2. Cek file spesifik yang diabaikan
  if (CONFIG.excludeFiles.includes(basename)) {
    return false;
  }
  
  // 3. Cek ukuran file (skip file terlalu besar)
  try {
    const stats = fs.statSync(filePath);
    const sizeKB = stats.size / 1024;
    if (sizeKB > CONFIG.maxFileSizeKB) {
      console.log(`⚠️  Skipping large file: ${basename} (${sizeKB.toFixed(2)} KB)`);
      return false;
    }
  } catch (err) {
    return false;
  }
  
  // 4. Cek ekstensi yang diambil
  return CONFIG.includeExtensions.includes(ext);
}

/**
 * Scan directory secara rekursif
 */
function scanDirectory(dir, fileList = [], stats = { scanned: 0, skipped: 0 }) {
  let files;
  
  try {
    files = fs.readdirSync(dir);
  } catch (err) {
    console.warn(`⚠️  Cannot read directory: ${dir}`);
    return fileList;
  }

  files.forEach(file => {
    const filePath = path.join(dir, file);
    let stat;
    
    try {
      stat = fs.statSync(filePath);
    } catch (err) {
      console.warn(`⚠️  Cannot stat: ${filePath}`);
      return;
    }

    if (stat.isDirectory()) {
      if (shouldExcludeDir(filePath)) {
        console.log(`🚫 Skipping dir: ${path.relative(CONFIG.projectRoot, filePath)}`);
        stats.skipped++;
      } else {
        scanDirectory(filePath, fileList, stats);
      }
    } else {
      stats.scanned++;
      
      if (isValidFile(file, filePath)) {
        fileList.push(filePath);
      } else {
        const ext = path.extname(file).toLowerCase();
        if (CONFIG.excludeExtensions.includes(ext)) {
          // Gambar/binary diabaikan (tidak perlu log)
        }
      }
    }
  });

  return fileList;
}

/**
 * Group files by directory
 */
function groupFilesByDirectory(filePaths) {
  const grouped = {};
  
  filePaths.forEach(filePath => {
    const relativePath = path.relative(CONFIG.projectRoot, filePath);
    const dir = path.dirname(relativePath) || 'root';
    
    if (!grouped[dir]) {
      grouped[dir] = [];
    }
    
    grouped[dir].push({
      fullPath: filePath,
      relativePath: relativePath,
      filename: path.basename(filePath),
      ext: path.extname(filePath),
    });
  });
  
  return grouped;
}

/**
 * Analyze file content
 */
function analyzeFile(filePath) {
  try {
    const content = fs.readFileSync(filePath, 'utf-8');
    const lines = content.split('\n');
    const stats = fs.statSync(filePath);
    
    return {
      content: content,
      lines: lines.length,
      codeLines: lines.filter(l => l.trim() && !l.trim().startsWith('#')).length,
      commentLines: lines.filter(l => l.trim().startsWith('#')).length,
      blankLines: lines.filter(l => !l.trim()).length,
      size: stats.size,
      sizeKB: (stats.size / 1024).toFixed(2),
    };
  } catch (err) {
    console.warn(`⚠️  Cannot read file: ${filePath}`);
    return null;
  }
}

/**
 * Generate output text
 */
function generateOutput(grouped) {
  let output = '';
  
  // ===== HEADER =====
  output += '═'.repeat(100) + '\n';
  output += '██╗    ██╗ █████╗ ████████╗███████╗██████╗      ██████╗ ██╗   ██╗ █████╗ ██╗     ██╗████████╗██╗   ██╗\n';
  output += '██║    ██║██╔══██╗╚══██╔══╝██╔════╝██╔══██╗    ██╔═══██╗██║   ██║██╔══██╗██║     ██║╚══██╔══╝╚██╗ ██╔╝\n';
  output += '██║ █╗ ██║███████║   ██║   █████╗  ██████╔╝    ██║   ██║██║   ██║███████║██║     ██║   ██║    ╚████╔╝ \n';
  output += '██║███╗██║██╔══██║   ██║   ██╔══╝  ██╔══██╗    ██║▄▄ ██║██║   ██║██╔══██║██║     ██║   ██║     ╚██╔╝  \n';
  output += '╚███╔███╔╝██║  ██║   ██║   ███████╗██║  ██║    ╚██████╔╝╚██████╔╝██║  ██║███████╗██║   ██║      ██║   \n';
  output += ' ╚══╝╚══╝ ╚═╝  ╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═╝     ╚══▀▀═╝  ╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝   ╚═╝      ╚═╝   \n';
  output += '═'.repeat(100) + '\n';
  output += '                    COMPLETE PYTHON CODE COLLECTION                    \n';
  output += '                    (Images & Binary Files Excluded)                    \n';
  output += '═'.repeat(100) + '\n\n';
  
  // ===== METADATA =====
  const totalFiles = Object.values(grouped).reduce((sum, files) => sum + files.length, 0);
  output += `📅 Generated: ${new Date().toLocaleString('id-ID')}\n`;
  output += `📁 Total Directories: ${Object.keys(grouped).length}\n`;
  output += `📄 Total Files: ${totalFiles}\n`;
  output += `🚫 Excluded Extensions: ${CONFIG.excludeExtensions.join(', ')}\n`;
  output += `🚫 Excluded Directories: ${CONFIG.excludeDirs.join(', ')}\n\n`;
  
  // ===== TABLE OF CONTENTS =====
  output += '═'.repeat(100) + '\n';
  output += '📋 TABLE OF CONTENTS\n';
  output += '═'.repeat(100) + '\n\n';
  
  let fileIndex = 1;
  Object.keys(grouped).sort().forEach((dir, dirIndex) => {
    output += `${dirIndex + 1}. 📁 ${dir}/\n`;
    grouped[dir].forEach(file => {
      output += `   ${fileIndex}. 📄 ${file.filename}\n`;
      fileIndex++;
    });
    output += '\n';
  });
  
  output += '\n\n';
  
  // ===== FILE CONTENTS =====
  let currentFileIndex = 1;
  
  Object.keys(grouped).sort().forEach(dir => {
    output += '\n' + '█'.repeat(100) + '\n';
    output += `📁 DIRECTORY: ${dir}\n`;
    output += '█'.repeat(100) + '\n\n';
    
    grouped[dir].forEach(file => {
      const analysis = analyzeFile(file.fullPath);
      
      if (!analysis) return; // Skip if cannot read
      
      output += '─'.repeat(100) + '\n';
      output += `📄 FILE #${currentFileIndex}: ${file.filename}\n`;
      output += `   Path: ${file.relativePath}\n`;
      output += `   Type: ${file.ext}\n`;
      output += `   Lines: ${analysis.lines} (Code: ${analysis.codeLines}, Comments: ${analysis.commentLines}, Blank: ${analysis.blankLines})\n`;
      output += `   Size: ${analysis.sizeKB} KB\n`;
      output += '─'.repeat(100) + '\n\n';
      
      output += analysis.content;
      output += '\n\n\n';
      
      currentFileIndex++;
    });
  });
  
  // ===== FOOTER =====
  output += '═'.repeat(100) + '\n';
  output += '                              END OF FILE                              \n';
  output += '═'.repeat(100) + '\n';
  
  return output;
}

/**
 * Generate statistics
 */
function generateStatistics(grouped) {
  let totalFiles = 0;
  let totalLines = 0;
  let totalCodeLines = 0;
  let totalCommentLines = 0;
  let totalBlankLines = 0;
  let totalSize = 0;
  
  const fileTypeCount = {};
  
  Object.values(grouped).forEach(files => {
    files.forEach(file => {
      const analysis = analyzeFile(file.fullPath);
      if (!analysis) return;
      
      totalFiles++;
      totalLines += analysis.lines;
      totalCodeLines += analysis.codeLines;
      totalCommentLines += analysis.commentLines;
      totalBlankLines += analysis.blankLines;
      totalSize += analysis.size;
      
      // Count by extension
      const ext = file.ext || 'no-ext';
      fileTypeCount[ext] = (fileTypeCount[ext] || 0) + 1;
    });
  });
  
  return {
    totalFiles,
    totalLines,
    totalCodeLines,
    totalCommentLines,
    totalBlankLines,
    totalSizeKB: (totalSize / 1024).toFixed(2),
    totalSizeMB: (totalSize / 1024 / 1024).toFixed(2),
    fileTypeCount,
  };
}

// ==================== MAIN FUNCTION ====================

function main() {
  console.log('═'.repeat(80));
  console.log('🚀 WATER QUALITY PROJECT - CODE COLLECTOR');
  console.log('═'.repeat(80));
  console.log('🔍 Scanning for code files (excluding images & binaries)...\n');
  
  const startTime = Date.now();
  const stats = { scanned: 0, skipped: 0 };
  
  // 1. Scan semua file
  const allFiles = scanDirectory(CONFIG.projectRoot, [], stats);
  
  console.log(`\n✅ Scan complete!`);
  console.log(`   Files scanned: ${stats.scanned}`);
  console.log(`   Directories skipped: ${stats.skipped}`);
  console.log(`   Valid files found: ${allFiles.length}\n`);
  
  // 2. Group by directory
  console.log('📂 Grouping files by directory...\n');
  const grouped = groupFilesByDirectory(allFiles);
  
  // 3. Generate statistics
  console.log('📊 Generating statistics...\n');
  const statistics = generateStatistics(grouped);
  
  console.log('═'.repeat(80));
  console.log('📊 STATISTICS');
  console.log('═'.repeat(80));
  console.log(`Total Directories: ${Object.keys(grouped).length}`);
  console.log(`Total Files: ${statistics.totalFiles}`);
  console.log(`Total Lines: ${statistics.totalLines.toLocaleString()}`);
  console.log(`  ├─ Code Lines: ${statistics.totalCodeLines.toLocaleString()}`);
  console.log(`  ├─ Comment Lines: ${statistics.totalCommentLines.toLocaleString()}`);
  console.log(`  └─ Blank Lines: ${statistics.totalBlankLines.toLocaleString()}`);
  console.log(`Total Size: ${statistics.totalSizeKB} KB (${statistics.totalSizeMB} MB)\n`);
  
  console.log('File Types:');
  Object.entries(statistics.fileTypeCount)
    .sort((a, b) => b[1] - a[1])
    .forEach(([ext, count]) => {
      console.log(`  ${ext.padEnd(10)} : ${count} files`);
    });
  
  console.log('\n');
  
  // 4. Generate output
  console.log('📝 Generating output file...\n');
  const output = generateOutput(grouped);
  
  // 5. Save to file
  const outputPath = path.join(CONFIG.projectRoot, CONFIG.outputFile);
  fs.writeFileSync(outputPath, output, 'utf-8');
  
  const endTime = Date.now();
  const duration = ((endTime - startTime) / 1000).toFixed(2);
  
  console.log('═'.repeat(80));
  console.log('✅ SUCCESS!');
  console.log('═'.repeat(80));
  console.log(`📁 Output file: ${CONFIG.outputFile}`);
  console.log(`📊 Output size: ${(output.length / 1024).toFixed(2)} KB`);
  console.log(`⏱️  Duration: ${duration} seconds`);
  console.log('\n🎉 All Python code has been collected successfully!\n');
}

// ==================== RUN ====================

try {
  main();
} catch (error) {
  console.error('❌ ERROR:', error.message);
  console.error(error.stack);
  process.exit(1);
}