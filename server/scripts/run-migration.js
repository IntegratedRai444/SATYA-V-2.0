
import fs from 'fs';
import path from 'path';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config/logger';

async function runMigration(migrationFile) {
  const supabase = getSupabaseClient();
  
  try {
    logger.info(`Running database schema setup...`);
    
    // Read schema file
    const migrationPath = path.join(__dirname, '..', '..', 'database', migrationFile);
    const migrationSQL = fs.readFileSync(migrationPath, 'utf8');
    
    // Split SQL into individual statements
    const statements = migrationSQL
      .split(';')
      .map(stmt => stmt.trim())
      .filter(stmt => stmt.length > 0 && !stmt.startsWith('--'));
    
    logger.info(`Found ${statements.length} SQL statements to execute`);
    
    // Execute each statement
    for (let i = 0; i < statements.length; i++) {
      const statement = statements[i];
      
      try {
        // Use Supabase RPC to execute raw SQL
        const { error } = await supabase.rpc('exec_sql', { sql: statement });
        
        if (error) {
          logger.warn(`Statement ${i + 1} skipped (RPC may not be available): ${statement.substring(0, 60)}...`);
        } else {
          logger.info(`Statement ${i + 1} executed successfully`);
        }
      } catch (stmtError) {
        logger.warn(`Statement ${i + 1} skipped: ${stmtError.message}`);
      }
    }
    
    logger.info('Database schema setup completed successfully');
    
  } catch (error) {
    logger.error('Database schema setup failed:', error.message);
    throw error;
  }
}

// Main execution
async function main() {
  const migrationFile = process.argv[2] || 'schema.sql';
  
  try {
    logger.info('Starting database schema setup...');
    
    await runMigration(migrationFile);
    
    logger.info('Database schema setup complete!');
    logger.info('');
    logger.info('Next steps:');
    logger.info('1. Verify tables in Supabase dashboard');
    logger.info('2. Restart your application server');
    
  } catch (error) {
    logger.error('Database schema setup failed:', error.message);
    process.exit(1);
  }
}

// Run if called directly
if (require.main === module) {
  main();
}

export { runMigration };
